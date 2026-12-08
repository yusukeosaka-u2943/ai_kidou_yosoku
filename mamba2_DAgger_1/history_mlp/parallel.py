"""Bounded spawn processes for independent cases, with private logs/cancellation."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time
import traceback

from .io import write_json

_STOP = None
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
WORKER_VARIABLE = "HISTORY_MLP_CASE_WORKERS"


class CaseCancelled(Exception):
    pass


def check_cancelled():
    if _STOP is not None and _STOP.is_set():
        raise CaseCancelled("Case cancelled after another case failed or the parent was interrupted")


def case_workers(c):
    if WORKER_VARIABLE in os.environ:
        try:
            value = int(os.environ[WORKER_VARIABLE])
        except ValueError as exc:
            raise ValueError(f"{WORKER_VARIABLE} must be an integer from 1 to 20") from exc
        if not 1 <= value <= 20:
            raise ValueError(f"{WORKER_VARIABLE} must be an integer from 1 to 20")
        return value
    return c.get("execution", {}).get("case_workers", 1)


@contextmanager
def worker_override(value):
    """Operational CLI override does not alter saved scientific fingerprints."""
    before = os.environ.get(WORKER_VARIABLE)
    if value is not None:
        os.environ[WORKER_VARIABLE] = str(value)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(WORKER_VARIABLE, None)
        else:
            os.environ[WORKER_VARIABLE] = before


def default_workers():
    """Conservative cap; no requirement to fill all 64 Threadripper cores."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, cpus))


@contextmanager
def limited_environment():
    before = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update({name: "1" for name in THREAD_VARIABLES})
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _initialize(stop):
    global _STOP
    _STOP = stop
    os.environ.update({name: "1" for name in THREAD_VARIABLES})
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _execute(worker, c, case, shared, phase, directory):
    check_cancelled()
    path = Path(directory)/f"{case['id']}.log"
    start = time.perf_counter()
    record = {"case_id": case["id"], "phase": phase, "pid": os.getpid(),
              "started_utc": datetime.now(timezone.utc).isoformat(), "log": str(path), "status": "running"}
    with path.open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            print(f"{phase} {case['id']} pid={os.getpid()}", flush=True)
            payload = worker(c, case, shared)
            record["status"] = "complete"
        except BaseException as exc:
            record.update(status="cancelled" if isinstance(exc, CaseCancelled) else "failed", error=str(exc))
            traceback.print_exc()
            raise
        finally:
            record.update(wall_sec=time.perf_counter()-start, finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(path.with_suffix(".json"), record)
    return payload, record


def run_cases(c, cases, worker, phase, shared=None):
    """Return results in manifest order, regardless of worker completion order.

    At most one native subprocess per worker is alive in the current case code.
    Failed jobs stop submissions and notify active sessions between requests.
    """
    if not cases:
        return []
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate case ids would share output directories")
    requested = case_workers(c)
    if isinstance(requested, bool) or not isinstance(requested, int) or not 1 <= requested <= 20:
        raise ValueError("execution.case_workers must be an integer from 1 to 20")
    count = min(requested, len(cases))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = Path(c["output_dir"])/"execution"/f"{phase}_{stamp}_{os.getpid()}"
    directory.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {"phase": phase, "requested_workers": requested, "effective_workers": count,
              "start_method": "spawn" if count > 1 else "serial", "thread_limit_per_worker": 1 if count > 1 else None,
              "status": "running", "completed": [], "total_cases": len(cases), "directory": str(directory)}
    result = {}
    def save():
        report["wall_sec"] = time.perf_counter()-start
        write_json(directory/"summary.json", report)
    def accept(case, value):
        payload, record = value
        result[case["id"]] = payload
        report["completed"].append(record)
        save()
        print(f"[{phase}] {len(result)}/{len(cases)} complete: {case['id']} ({record['wall_sec']:.1f}s)", flush=True)
    save()
    print(f"[{phase}] case workers={count}; worker logs: {directory}", flush=True)
    try:
        if count == 1:
            for case in cases:
                accept(case, _execute(worker,c,case,shared,phase,directory))
        else:
            context = mp.get_context("spawn")
            stop = context.Event()
            with limited_environment():
                pool = ProcessPoolExecutor(max_workers=count, mp_context=context, initializer=_initialize, initargs=(stop,))
                pending = {}
                iterator = iter(cases)
                try:
                    for _ in range(count):
                        case = next(iterator)
                        pending[pool.submit(_execute,worker,c,case,shared,phase,str(directory))] = case
                    while pending:
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            case = pending.pop(future)
                            try:
                                accept(case, future.result())
                            except BaseException:
                                report["failed_case"] = case["id"]
                                raise
                        # Submit only after all just-finished jobs were checked.
                        for _ in range(count-len(pending)):
                            case = next(iterator, None)
                            if case is None:
                                break
                            pending[pool.submit(_execute,worker,c,case,shared,phase,str(directory))] = case
                except BaseException:
                    stop.set()
                    for future in pending:
                        future.cancel()
                    raise
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        save()
    return [result[case["id"]] for case in cases]

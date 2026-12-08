"""Offline validation of saved fifty-second episodes and position metrics.

This module never opens native sessions, executes a policy, or runs a job.
Candidate dense trajectories are not stored by the bounded-memory teacher, so
verification checks recorded numerical minima and labels without claiming to
recompute absent candidate trajectories.
"""
import argparse
from pathlib import Path

import numpy as np

from . import SCHEMA
from .features import history_window
from .io import decode_teacher_status, fingerprint, iter_records, load_episode, read_json, write_json, sha256
from .metrics import metric_values


def _check_score(score, episode):
    expected = metric_values(episode["states"], episode["reference"], episode["times"])
    keys = ["rmse_3d_m", "max_3d_m", "sum_squared_3d_m2"] + [f"rmse_{axis}_m" for axis in "XYZRTN"]
    for part in (None, "startup", "full_history"):
        a, b = (score, expected) if part is None else (score[part], expected[part])
        if a["n_points"] != b["n_points"]:
            raise ValueError("saved position metric count differs from dense arrays")
        for key in keys:
            if a[key] is None or b[key] is None:
                if a[key] is not b[key]:
                    raise ValueError("saved empty metric differs")
            else:
                np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-15)


def verify_episode(path):
    """Read a single saved episode and validate its causal control/history grid."""
    episode = load_episode(path)
    if episode.get("data_role") == "evaluation" and any(key.startswith("teacher_") for key in episode):
        raise ValueError("evaluation trace contains teacher data")
    for index in range(len(episode["feature_times"])):
        history = history_window(episode["features"], index, points=60)
        n = int(episode["history_valid_points"][index])
        if history.shape != (60, 19) or not np.array_equal(history[-n:], episode["features"][max(0, index-59):index+1]):
            raise ValueError("saved history rows differ")
        if 60-n and not np.array_equal(history[:60-n], np.repeat(episode["features"][:1], 60-n, axis=0)):
            raise ValueError("history startup padding is not repeat-initial")
    return episode


def _verify_teacher_records(path, episode):
    if episode["split"] != "train" or episode.get("data_role", "collection") != "collection":
        if Path(path).exists():
            raise ValueError("non-training/evaluation trace has forbidden candidate data")
        return 0
    if not Path(path).exists():
        raise ValueError("train collection candidate audit is missing; not independently verified")
    count = 0
    for index, record in enumerate(iter_records([path])):
        if index >= len(episode["decision_times"]):
            raise ValueError("candidate records extend beyond committed episode")
        t = int(episode["decision_times"][index])
        if record["t_TCG"] != t or record["history_row_index"] != index:
            raise ValueError("candidate history/time alignment differs")
        if record["history_fingerprint"] != fingerprint(history_window(episode["features"], index, 60)):
            raise ValueError("candidate causal history fingerprint differs")
        np.testing.assert_array_equal(record["initial_state_si"], episode["states"][t])
        if record["applied_S"] != episode["applied_S"][index]:
            raise ValueError("candidate record altered the actual applied S")
        candidates = record["candidates"]
        good = [row for row in candidates if not row["failed"]]
        if good:
            numerical_minimum = min(row["objective"] for row in good)
            np.testing.assert_allclose(record["selected_objective"], numerical_minimum, rtol=1e-12, atol=0.)
            chosen = [row for row in good if row["S"] == record["selected_S"]]
            if not chosen:
                raise ValueError("selected teacher S was not a successful attempted candidate")
            np.testing.assert_allclose(chosen[0]["objective"], numerical_minimum, rtol=1e-12, atol=0.)
        if episode["teacher_valid"][index]:
            if record["teacher_S"] != episode["teacher_S"][index] or record["selected_S"] != episode["teacher_S"][index]:
                raise ValueError("saved teacher label differs from numerical recorded selection")
        elif record["teacher_S"] is not None:
            raise ValueError("invalid label must not have a fabricated finite teacher S")
        if decode_teacher_status(episode["teacher_status"][index])["status"] != record["status"]:
            raise ValueError("teacher status differs from candidate audit")
        count += 1
    if count != len(episode["decision_times"]):
        raise ValueError("candidate audit count differs from committed intervals")
    return count


def verify(directory, output=None):
    """Stream saved files only; writes a report only when output is supplied."""
    directory=Path(directory).resolve()
    if not directory.is_dir():raise FileNotFoundError(directory)
    configuration=read_json(directory/'config.resolved.json')
    if configuration.get('schema')!=SCHEMA:raise ValueError('old/missing saved-run schema')
    from .cases import CaseStore,validate_case_store
    from .storage import EpisodeCatalog
    store=validate_case_store(configuration,CaseStore(directory/'cases.sqlite3'));catalog=EpisodeCatalog(directory)
    expected=configuration['random']['split_counts']
    counts={g:{s:0 for s in ('train','validation','test')} for g in catalog.generations()}
    counts.setdefault(0,{s:0 for s in ('train','validation','test')})
    episodes=records=trajectories=0
    for path in (directory / "collections").glob("*/*/*/episode.npz"):
        episode = verify_episode(path)
        if not episode['complete']:raise ValueError('episode.npz is an incomplete collection')
        expected_case=store.get(episode['case_id'])
        if expected_case!=episode['case']:raise ValueError('saved episode differs from frozen case store')
        generation=episode['generation'];split=episode['split']
        if path.relative_to(directory/'collections').parts[:3]!=(f'{generation:03d}',split,episode['case_id']):
            raise ValueError('collection path and episode identity differ')
        entry=catalog.lookup(episode['case_id'],generation)
        if entry is None or entry.get('status')!='complete' or Path(entry['path']).resolve()!=path.resolve() or entry.get('sha256')!=sha256(path):
            raise ValueError('saved episode is not an authenticated completed catalog entry')
        counts.setdefault(generation,{s:0 for s in expected})[split]+=1
        records += _verify_teacher_records(path.parent / "candidates.jsonl.gz", episode)
        episodes += 1
    for path in (directory / "evaluation").glob("*/*/*/metrics.json"):
        scores = read_json(path)
        for score in scores.values():
            source = score.get("source_episode_path")
            if source is None:
                if score.get("complete"):
                    raise ValueError("complete metric has no saved trajectory source")
                continue
            source = Path(source).resolve()
            if not source.is_relative_to(directory):
                raise ValueError("saved metric trajectory source leaves the run root")
            episode = verify_episode(source)
            _check_score(score, episode)
            trajectories += 1
    if episodes==0:raise ValueError('no completed saved episodes; nothing verified')
    complete=store.complete and counts[0]==expected
    for generation,value in counts.items():
        if generation:complete=complete and value==dict(train=expected['train'],validation=0,test=0)
        for split,n in value.items():complete=complete and catalog.count(split=split,generation=generation)==n
    result = {"verified":bool(complete),"status":"complete" if complete else "incomplete",
              "verified_scope":"saved episodes/catalog and recorded metrics only; no physical recomputation",
              "expected_initial_counts":expected,"verified_counts_by_generation":counts,"episode_count":episodes, "candidate_record_count": records,
              "evaluated_trajectory_count": trajectories,
              "checks": "new schema; dense1Hz/control50s/history60 grid; actual vs teacher separation; recorded finite teacher minima; dense3D/RTN startup/full-history metrics",
              "candidate_trajectory_recomputed": False,
              "limitation": "candidate dense trajectories are not retained; candidate physics/objectives are not independently recomputed"}
    if output is not None:
        write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    print(verify(args.directory, output=args.output))

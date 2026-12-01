"""Explicit, resumable independent-uniform case sampling backed by SQLite.

Import and read-only CaseStore construction never draw a case. Sampling occurs
only in load_or_create_case_store, called by the explicit later plan command.
Rows cannot be updated/deleted; RNG states and rows commit in the same batch.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote

import numpy as np

from . import SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint

SPLITS = ("train", "validation", "test")
ELEMENT_ORDER = ("a_km", "rishin_e", "i_rad", "LargeOmega_rad", "small_omega_rad", "heikin_M0_rad")
SAMPLING_VERSION = "independent-uniform-sqlite-v5"


def utc_string(value):
    value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S:") + f"{value.microsecond * 1000:09d}"


def parse_utc(value):
    if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d:\d{9}", value):
        return datetime.strptime(value[:19], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=timezone.utc, microsecond=int(value[20:29]) // 1000)
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("UTC timestamp requires an explicit timezone")
    return result.astimezone(timezone.utc)


def sampling_contract(c):
    return {"schema": SCHEMA, "sampling_version": SAMPLING_VERSION,
            "random": c["random"], "duration_sec": c["duration_sec"],
            "smoke_test": c["smoke_test"], "UTC_initialization_envelope_sec": c["duration_sec"] + 1}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _read_metadata(connection):
    try:
        metadata = {key: json.loads(value) for key, value in connection.execute("SELECT key,value FROM metadata")}
    except (sqlite3.DatabaseError, ValueError) as exc:
        raise ValueError("not a readable v5 no-search SQLite case store") from exc
    if metadata.get("schema") != SCHEMA or metadata.get("sampling_version") != SAMPLING_VERSION:
        raise ValueError("incompatible case-store schema: old JSON/teacher case data cannot be reused")
    return metadata


def _save_metadata(connection, metadata):
    connection.executemany("INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
                           ((key, _json(value)) for key, value in metadata.items()))


@contextmanager
def _readonly_connection(path):
    value = Path(path).resolve().as_posix()
    # Four slashes represent a UNC path with an empty URI authority on Windows.
    uri = "file:////" + quote(value.lstrip("/"), safe="/:") if value.startswith("//") else "file:" + quote(value, safe="/:")
    connection = sqlite3.connect(uri + "?mode=ro", uri=True, timeout=60)
    connection.execute("PRAGMA query_only=ON")
    try:
        yield connection
    finally:
        connection.close()


def _row_case(row):
    return {"draw_index": row[0], "id": row[1], "split": row[2],
            "patch": json.loads(row[3]), "condition_fingerprint": row[4]}


class CaseStore:
    """Read-only lazy case view; no creation, sampling, or native operations."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"case store does not exist (run explicit plan later): {self.path}")
        with _readonly_connection(self.path) as con:
            self.metadata = _read_metadata(con)
            n, low, high = con.execute("SELECT COUNT(*),MIN(draw_index),MAX(draw_index) FROM cases").fetchone()
            if n != self.metadata["generated_count"] or (n and (low != 0 or high != n - 1)):
                raise ValueError("case-store rows/progress are inconsistent")
            actual = {split: 0 for split in SPLITS}
            actual.update(dict(con.execute("SELECT split,COUNT(*) FROM cases GROUP BY split")))
            if set(actual) != set(SPLITS):
                raise ValueError("unknown case split")
            expected = self.metadata["sampling_contract"]["random"]["split_counts"]
            if any(actual[s] != expected[s] - self.metadata["remaining_counts"][s] for s in SPLITS):
                raise ValueError("case-store split counts/RNG progress are inconsistent")
            if self.metadata["complete"] and (actual != expected or n != sum(expected.values())):
                raise ValueError("incomplete case store marked complete")
            self._counts = actual

    @property
    def count(self):
        return self.metadata["generated_count"]

    @property
    def counts(self):
        return self._counts.copy()

    @property
    def complete(self):
        return self.metadata["complete"]

    @property
    def identity(self):
        return fingerprint({"schema": SCHEMA,
                            "sampling_contract_fingerprint": self.metadata["sampling_contract_fingerprint"],
                            "case_digest": self.metadata["case_digest"], "count": self.count})

    def __len__(self):
        return self.count

    def __iter__(self):
        with _readonly_connection(self.path) as con:
            for row in con.execute("SELECT draw_index,id,split,patch_json,condition_fingerprint FROM cases ORDER BY draw_index"):
                yield _row_case(row)

    def iter_split(self, split):
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split}")
        with _readonly_connection(self.path) as con:
            for row in con.execute("SELECT draw_index,id,split,patch_json,condition_fingerprint FROM cases WHERE split=? ORDER BY draw_index", (split,)):
                yield _row_case(row)

    def get(self, case_id):
        with _readonly_connection(self.path) as con:
            row = con.execute("SELECT draw_index,id,split,patch_json,condition_fingerprint FROM cases WHERE id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return _row_case(row)


def validate_case_store(c, store, require_complete=True):
    if not isinstance(store, CaseStore):
        raise TypeError("a v5 CaseStore is required, not a legacy teacher manifest")
    if store.metadata["sampling_contract_fingerprint"] != fingerprint(sampling_contract(c)):
        raise ValueError("case-store sampling contract differs; no overwrite or resampling is allowed")
    if require_complete and not store.complete:
        raise ValueError("case drawing is incomplete; explicitly resume plan before collection")
    return store


def _initial_metadata(c):
    r = c["random"]
    generators = {name: np.random.default_rng(r[f"{name}_seed"]) for name in ("orbit", "epoch", "split")}
    return {"schema": SCHEMA, "sampling_version": SAMPLING_VERSION,
            "sampling_contract": sampling_contract(c),
            "sampling_contract_fingerprint": fingerprint(sampling_contract(c)),
            "seeds": {name: r[name] for name in ("orbit_seed", "epoch_seed", "split_seed")},
            "rng_states": {key: rng.bit_generator.state for key, rng in generators.items()},
            "generated_count": 0, "remaining_counts": r["split_counts"].copy(),
            "complete": False, "case_digest": fingerprint({"initial": sampling_contract(c)}),
            "reference_kind": "NRLMSIS 2.1 simulation; not observed ground truth",
            "sampling": "independent uniform UTC microseconds and six Kepler elements; split allocation uniformly without replacement",
            "altitude_definition": "a-R_E; no perigee/apogee filtering or data-availability resampling"}


def _draw_case(c, index, remaining, orbit_rng, epoch_rng, split_rng):
    r = c["random"]
    total = sum(remaining.values())
    pick = int(split_rng.integers(0, total))
    for split in SPLITS:
        if pick < remaining[split]:
            remaining[split] -= 1
            break
        pick -= remaining[split]
    first, limit = parse_utc(r["period_start"]), parse_utc(r["period_end"])
    envelope = timedelta(seconds=c["duration_sec"] + 1)
    width = (limit - envelope - first) // timedelta(microseconds=1)
    if width <= 0:
        raise ValueError("sampling calendar cannot contain complete cases")
    elements = {name: float(orbit_rng.uniform(*r["elements"][name])) for name in ELEMENT_ORDER}
    start = first + timedelta(microseconds=int(epoch_rng.integers(0, width)))
    patch = {**elements, "utc_start": utc_string(start), "utc_end": utc_string(start + envelope)}
    return {"id": f"{r['case_id_prefix']}{index:06d}", "split": split,
            "patch": patch, "draw_index": index, "condition_fingerprint": fingerprint(patch)}


def load_or_create_case_store(c, path):
    """EXPLICIT expensive operation: create/resume immutable random cases.

    Does not propagate an orbit. Each batch is atomic, including RNG states.
    A different sampling contract is rejected, never silently overwritten.
    """
    from .config import validate
    validate(c)
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path), timeout=60) as con:
        con.execute("PRAGMA journal_mode=DELETE")  # WAL is unsuitable for shared filesystems.
        con.execute("BEGIN IMMEDIATE")
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone()
        if not exists:
            if con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone():
                raise ValueError("existing SQLite file is not an empty/new case store")
            con.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            con.execute("CREATE TABLE cases(draw_index INTEGER PRIMARY KEY,id TEXT UNIQUE NOT NULL,split TEXT NOT NULL CHECK(split IN ('train','validation','test')),patch_json TEXT NOT NULL,condition_fingerprint TEXT UNIQUE NOT NULL)")
            con.execute("CREATE INDEX cases_split_draw ON cases(split,draw_index)")
            con.execute("CREATE TRIGGER immutable_case_update BEFORE UPDATE ON cases BEGIN SELECT RAISE(ABORT,'immutable cases'); END")
            con.execute("CREATE TRIGGER immutable_case_delete BEFORE DELETE ON cases BEGIN SELECT RAISE(ABORT,'immutable cases'); END")
            _save_metadata(con, _initial_metadata(c))
        metadata = _read_metadata(con)
        if metadata["sampling_contract_fingerprint"] != fingerprint(sampling_contract(c)):
            raise ValueError("existing cases use different seed/conditions; refusing overwrite or redraw")
        con.commit()
    validate_case_store(c, CaseStore(path), require_complete=False)
    with sqlite3.connect(str(path), timeout=60) as con:
        while True:
            con.execute("BEGIN IMMEDIATE")
            metadata = _read_metadata(con)
            if metadata["complete"]:
                con.commit()
                break
            generators = {key: np.random.default_rng() for key in ("orbit", "epoch", "split")}
            for key, rng in generators.items():
                rng.bit_generator.state = metadata["rng_states"][key]
            rows = []
            count = min(c["case_store"]["batch_size"], sum(metadata["remaining_counts"].values()))
            for _ in range(count):
                case = _draw_case(c, metadata["generated_count"], metadata["remaining_counts"], generators["orbit"], generators["epoch"], generators["split"])
                rows.append((case["draw_index"], case["id"], case["split"], _json(case["patch"]), case["condition_fingerprint"]))
                metadata["generated_count"] += 1
                metadata["case_digest"] = fingerprint({"previous": metadata["case_digest"], "case": case})
            con.executemany("INSERT INTO cases(draw_index,id,split,patch_json,condition_fingerprint) VALUES(?,?,?,?,?)", rows)
            metadata["rng_states"] = {key: rng.bit_generator.state for key, rng in generators.items()}
            metadata["complete"] = sum(metadata["remaining_counts"].values()) == 0
            _save_metadata(con, metadata)
            con.commit()
    return validate_case_store(c, CaseStore(path))

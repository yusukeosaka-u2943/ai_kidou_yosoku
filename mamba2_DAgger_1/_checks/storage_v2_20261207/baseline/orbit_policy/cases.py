"""Lazy, immutable independent-uniform cases with transactional RNG recovery.

Import and configuration never draw a case. Only the explicit creation function
advances persisted orbit/epoch/split RNGs; data availability never changes draws.
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from . import SCHEMA
from .io import fingerprint

ELEMENT_ORDER = ("a_km", "rishin_e", "i_rad", "LargeOmega_rad", "small_omega_rad", "heikin_M0_rad")
SPLITS = ("train", "validation", "test")
SAMPLING_VERSION = "sqlite-independent-uniform-remaining-split-v1"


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


def _counts(c):
    value = c["random"]["split_counts"]
    if not isinstance(value, dict) or set(value) != set(SPLITS):
        raise ValueError("split_counts must map train/validation/test to counts")
    if any(isinstance(value[k], bool) or not isinstance(value[k], int) or value[k] < 0 for k in SPLITS):
        raise ValueError("split counts must be nonnegative integers")
    if sum(value.values()) < 1:
        raise ValueError("at least one explicitly requested case is required")
    return {k: value[k] for k in SPLITS}


def sampling_contract(c):
    r = c["random"]
    _counts(c)
    if set(r["elements"]) != set(ELEMENT_ORDER):
        raise ValueError("all six independent orbital ranges are required")
    prefix = r.get("case_id_prefix", "case_")
    if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
        raise ValueError("invalid case ID prefix")
    return {"schema": SCHEMA, "random": r, "duration_sec": int(c["duration_sec"]),
            "case_id_prefix": prefix, "sampling_version": SAMPLING_VERSION,
            "UTC_initialization_envelope_sec": int(c["duration_sec"]) + 1,
            "epoch_grid": "UTC microseconds, exclusive latest start",
            "sampling": "independent uniform six elements and epoch; random exact-count split without replacement",
            "altitude_definition": "a-R_E; retain out-of-range perigee/apogee",
            "no_resampling_for_coverage": True}


def _dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _meta(connection):
    return {key: json.loads(value) for key, value in connection.execute("SELECT key,value FROM metadata")}


class CaseStore:
    """A read-only SQLite view; iteration has constant case-count memory."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with self._connect() as connection:
            metadata = _meta(connection)
            count = connection.execute("SELECT count(*) FROM cases").fetchone()[0]
        if metadata.get("schema") != SCHEMA or metadata.get("version") != SAMPLING_VERSION:
            raise ValueError("incompatible case store schema")
        self.contract = metadata["contract"]
        self.identity = metadata["identity"]
        self.count = count
        self.counts = metadata["counts"]
        self.complete = metadata["complete"]
        if self.identity != fingerprint(self.contract) or count != metadata["next_index"]:
            raise ValueError("case-store identity/progress mismatch")
        self.expected_counts = dict(self.contract["random"]["split_counts"])

    def _connect(self):
        # URI escaping is handled by Path.as_uri, including spaces/non-ASCII.
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)

    def __len__(self):
        return self.count

    def __iter__(self):
        with self._connect() as connection:
            for (payload,) in connection.execute("SELECT payload FROM cases ORDER BY draw_index"):
                yield json.loads(payload)

    def iter_split(self, split):
        if split not in SPLITS:
            raise ValueError("unknown split")
        with self._connect() as connection:
            for (payload,) in connection.execute("SELECT payload FROM cases WHERE split=? ORDER BY draw_index", (split,)):
                yield json.loads(payload)

    def get(self, case_id):
        with self._connect() as connection:
            row = connection.execute("SELECT payload FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return json.loads(row[0])


SQLiteCaseStore = CaseStore


def load_or_create_case_store(config, path, *, batch_size=256, max_new_cases=None):
    """Explicitly create/resume metadata draws; commit each batch with its RNG.

    max_new_cases is only an interruption boundary for tiny persistence checks.
    It never changes the requested experiment or redraws an existing condition.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_new_cases is not None and (isinstance(max_new_cases, bool) or not isinstance(max_new_cases, int) or max_new_cases < 0):
        raise ValueError("max_new_cases must be a nonnegative integer")
    contract = sampling_contract(config)
    identity = fingerprint(contract)
    from .contracts import ensure_output_path
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA synchronous=FULL")
        connection.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS cases(draw_index INTEGER PRIMARY KEY,case_id TEXT UNIQUE NOT NULL,
          split TEXT NOT NULL CHECK(split IN ('train','validation','test')),condition_fingerprint TEXT UNIQUE NOT NULL,payload TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS cases_split ON cases(split,draw_index);
        CREATE TRIGGER IF NOT EXISTS cases_no_update BEFORE UPDATE ON cases BEGIN SELECT RAISE(ABORT,'immutable case'); END;
        CREATE TRIGGER IF NOT EXISTS cases_no_delete BEFORE DELETE ON cases BEGIN SELECT RAISE(ABORT,'immutable case'); END;
        """)
        connection.execute("BEGIN IMMEDIATE")
        metadata = _meta(connection)
        if not metadata:
            rngs = {name: np.random.default_rng(config["random"][name + "_seed"]) for name in ("orbit", "epoch", "split")}
            metadata = {"schema": SCHEMA, "version": SAMPLING_VERSION, "contract": contract,
                        "identity": identity, "next_index": 0, "complete": False,
                        "counts": {name: 0 for name in SPLITS}, "remaining": _counts(config),
                        "rng": {name: rng.bit_generator.state for name, rng in rngs.items()}}
            connection.executemany("INSERT INTO metadata VALUES (?,?)", [(key, _dump(value)) for key, value in metadata.items()])
        elif metadata.get("identity") != identity or metadata.get("contract") != contract:
            raise ValueError("saved case sampling plan differs; no case was replaced")
        connection.commit()
        first, limit = (parse_utc(config["random"][key]) for key in ("period_start", "period_end"))
        envelope = timedelta(seconds=int(config["duration_sec"]) + 1)
        latest = limit - envelope
        delta = latest - first
        width = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
        if width <= 0:
            raise ValueError("sampling period cannot contain the UTC envelope")
        drawn = 0
        while not metadata["complete"] and (max_new_cases is None or drawn < max_new_cases):
            connection.execute("BEGIN IMMEDIATE")
            metadata = _meta(connection)
            rngs = {name: np.random.default_rng() for name in ("orbit", "epoch", "split")}
            for name, rng in rngs.items():
                rng.bit_generator.state = metadata["rng"][name]
            remaining = dict(metadata["remaining"])
            quota = min(batch_size, sum(remaining.values()))
            if max_new_cases is not None:
                quota = min(quota, max_new_cases - drawn)
            for _ in range(quota):
                index = metadata["next_index"]
                ticket = int(rngs["split"].integers(sum(remaining.values())))
                for split in SPLITS:
                    if ticket < remaining[split]:
                        break
                    ticket -= remaining[split]
                remaining[split] -= 1
                elements = {name: float(rngs["orbit"].uniform(*config["random"]["elements"][name])) for name in ELEMENT_ORDER}
                start = first + timedelta(microseconds=int(rngs["epoch"].integers(width)))
                patch = {**elements, "utc_start": utc_string(start), "utc_end": utc_string(start + envelope)}
                case_id = f"{contract['case_id_prefix']}{index:06d}"
                condition = fingerprint(patch)
                case = {"id": case_id, "case_id": case_id, "split": split, "patch": patch,
                        "draw_index": index, "condition_fingerprint": condition,
                        "sampling_identity": identity,
                        "seed_provenance": {name + "_seed": config["random"][name + "_seed"] for name in rngs}}
                connection.execute("INSERT INTO cases VALUES (?,?,?,?,?)", (index, case_id, split, condition, _dump(case)))
                metadata["next_index"] += 1
                metadata["counts"][split] += 1
                drawn += 1
            metadata.update(remaining=remaining, complete=not any(remaining.values()),
                            rng={name: rng.bit_generator.state for name, rng in rngs.items()})
            connection.executemany("UPDATE metadata SET value=? WHERE key=?", [(_dump(value), key) for key, value in metadata.items()])
            connection.commit()
        return CaseStore(path)
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()



def validate_case_store(config,store):
    """Pure persisted-plan contract check; never samples or repairs cases."""
    contract=sampling_contract(config)
    if store.identity!=fingerprint(contract) or store.contract!=contract:
        raise ValueError('saved case-store conditions differ')
    expected=_counts(config)
    if (not store.complete or store.counts!=expected or store.count!=sum(expected.values())):
        raise ValueError('saved case-store counts/incomplete plan differ')
    return store

"""Canonical fingerprints and atomic JSON persistence for reproducible runs."""
from pathlib import Path
import hashlib
import json
import os
import uuid
import random

import numpy as np


def _encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"JSON cannot encode {type(value).__name__}")


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False, default=_encode)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    from .contracts import ensure_output_path
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False,
                         allow_nan=False, default=_encode) + "\n"
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_npz(path, **values):
    from .contracts import ensure_output_path
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(handle, **values)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


_FORBIDDEN = {"actions", "teacher_S", "teacher_actions", "behavior_actions", "candidates", "candidate_records", "teacher_labels"}
_ARRAYS = ("times", "states", "reference", "features", "applied_S", "decision_times")


def validate_episode(episode):
    """Strict no-label format, also admitting tiny artificial interval fixtures."""
    from . import SCHEMA
    if episode.get("schema") != SCHEMA:
        raise ValueError("incompatible episode schema")
    if _FORBIDDEN.intersection(episode):
        raise ValueError("search/teacher label fields are forbidden")
    for key in ("case", "case_id", "id", "split", "generation", "complete", "collection_kind", "native_identity"):
        if key not in episode:
            raise ValueError("episode metadata missing: " + key)
    case = episode["case"]
    if (not isinstance(case, dict) or not isinstance(case.get("patch"), dict)
            or case.get("id") != episode["id"] or episode["case_id"] != episode["id"]
            or case.get("split") != episode["split"]):
        raise ValueError("episode case identity/split mismatch")
    if episode["split"] not in ("train", "validation", "test"):
        raise ValueError("unknown episode split")
    generation = episode["generation"]
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("invalid episode generation")
    if not isinstance(episode["complete"], bool):
        raise ValueError("complete must be boolean")
    if episode["collection_kind"] not in ("initial_S1", "self_rollout"):
        raise ValueError("unknown collection kind")
    if not isinstance(episode["native_identity"], str) or not episode["native_identity"]:
        raise ValueError("native identity is required")
    for key in _ARRAYS:
        if key not in episode or not isinstance(episode[key], np.ndarray) or episode[key].dtype.hasobject:
            raise ValueError("missing/non-array episode field: " + key)
        if not np.isfinite(episode[key]).all():
            raise ValueError("nonfinite episode field: " + key)
    times = episode["times"]
    n = len(times)
    if (n < 1 or times.ndim != 1 or not np.issubdtype(times.dtype, np.integer)
            or not np.array_equal(times, np.arange(n))):
        raise ValueError("times must be contiguous integer TCG seconds from zero")
    for key, shape in (("states", (n, 6)), ("reference", (n, 6)), ("features", (n, 19)),
                       ("applied_S", (n-1,)), ("decision_times", (n-1,))):
        if episode[key].shape != shape:
            raise ValueError("wrong episode shape: " + key)
    if (not np.issubdtype(episode["decision_times"].dtype, np.integer)
            or not np.array_equal(episode["decision_times"], times[:-1])):
        raise ValueError("decision times are not interval origins")
    if not np.array_equal(episode["states"][0], episode["reference"][0]):
        raise ValueError("DTM and NRL must share their initial six-vector")
    if episode["collection_kind"] == "initial_S1" and (np.any(episode["applied_S"] != 1.0) or episode.get("model_identity") is not None):
        raise ValueError("initial_S1 records actual constant control, never policy labels")
    if n > 1 and not np.array_equal(episode["features"][1:, 13], episode["applied_S"]):
        raise ValueError("history previous-S differs from actual applied S")
    if "reference_times" in episode and not np.array_equal(episode["reference_times"], times):
        raise ValueError("NRL/DTM time mismatch")
    if "duration_sec" in episode:
        duration = episode["duration_sec"]
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 1:
            raise ValueError("invalid episode duration")
        if n > duration+1 or (episode["complete"] and n != duration+1):
            raise ValueError("episode endpoints do not cover its duration")
    return episode


def save_episode(path, episode):
    validate_episode(episode)
    arrays, metadata = {}, {}
    for key, value in episode.items():
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError("object arrays cannot be persisted")
            arrays[key] = value
        else:
            metadata[key] = value
    arrays["metadata_json"] = np.array(json.dumps(metadata, default=_encode, allow_nan=False))
    atomic_npz(path, **arrays)


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        if "metadata_json" not in data.files:
            raise ValueError("episode metadata missing")
        metadata = json.loads(str(data["metadata_json"].item()))
        if not isinstance(metadata, dict):
            raise ValueError("invalid episode metadata")
        keys = set(data.files)-{"metadata_json"}
        if keys.intersection(metadata):
            raise ValueError("metadata/array field collision")
        result = {**metadata, **{key: data[key].copy() for key in keys}}
    return validate_episode(result)


def capture_rng():
    import torch
    state = np.random.get_state()
    result = {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
              "torch_cpu": torch.get_rng_state().tolist()}
    if torch.cuda.is_available():
        result["torch_cuda"] = [value.tolist() for value in torch.cuda.get_rng_state_all()]
    return result


def restore_rng(saved):
    import torch
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, (tuple, list)) else value
    random.setstate(tuples(saved["python"]))
    state = saved["numpy"]
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(torch.tensor(saved["torch_cpu"], dtype=torch.uint8))
    if saved.get("torch_cuda"):
        if not torch.cuda.is_available():
            raise ValueError("cannot restore CUDA RNG on a CPU-only runtime")
        torch.cuda.set_rng_state_all([torch.tensor(value, dtype=torch.uint8) for value in saved["torch_cuda"]])


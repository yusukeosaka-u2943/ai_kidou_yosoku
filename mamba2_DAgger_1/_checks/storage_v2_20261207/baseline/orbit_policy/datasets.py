"""Lazy train-only teacher regression data with bounded case-local sampling."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
import hashlib
import json
import math

import numpy as np
import torch
from torch.utils.data import Dataset

from . import SCHEMA
from .features import FEATURE_NAMES, finite, transform, history_window, history_reference, HISTORY_STARTUP
from .io import fingerprint, load_episode, sha256, decode_teacher_status


def episode_key(episode):
    return str(episode.get("case_id", episode.get("id"))), int(episode.get("generation", 0))


def _grid(episode):
    if episode.get("schema") != SCHEMA or episode.get("split") not in ("train", "validation", "test"):
        raise ValueError("episode requires the current schema and explicit case split")
    features = finite(episode["features"], "episode features")
    times = np.asarray(episode["feature_times"])
    decisions = np.asarray(episode["decision_times"])
    if (features.ndim != 2 or features.shape[1] != 19 or len(features) < 2
            or not np.array_equal(times, np.arange(len(features))*50)
            or not np.array_equal(decisions, times[:-1])):
        raise ValueError("episode requires 50-second features and endpoint-free decisions")
    duration = int(times[-1])
    if (not np.array_equal(episode["times"], np.arange(duration+1))
            or np.asarray(episode["states"]).shape != (duration+1, 6)
            or np.asarray(episode["reference"]).shape != (duration+1, 6)
            or np.asarray(episode["applied_S"]).shape != (len(decisions),)):
        raise ValueError("dense states/reference and held controls do not align")
    finite(episode["states"], "states")
    finite(episode["reference"], "reference")
    finite(episode["applied_S"], "actual held S")
    if "actions" in episode or "behavior_actions" in episode:
        raise ValueError("legacy action aliases are forbidden")
    return len(decisions)


def validate_evaluation_episode(episode):
    """Evaluation uses observed trajectories and never requires fake labels."""
    _grid(episode)
    if episode["split"] not in ("validation", "test"):
        raise ValueError("evaluation episode must have validation/test split")
    if any(key.startswith("teacher_") for key in episode):
        raise ValueError("evaluation episodes must contain no teacher arrays/metadata")
    return episode


def _statuses(episode, length):
    values = np.asarray(episode["teacher_status"])
    if values.shape != (length,):
        raise ValueError("teacher_status must align with decision rows")
    result = []
    for value in values:
        parsed = decode_teacher_status(value)
        if not isinstance(parsed, dict) or parsed.get("status") not in (
                "converged", "budget_limited", "unidentifiable", "failed"):
            raise ValueError("teacher_status requires an explicit recognized JSON status")
        result.append(parsed)
    return result


def teacher_rows(episode, *, reject_failed_teacher=True, allow_budget_limited_teacher=True):
    length = _grid(episode)
    if episode.get("data_role", "collection") != "collection":
        raise ValueError("evaluation traces cannot enter TeacherDataset")
    if episode["split"] != "train" or not episode.get("teacher_generation_complete", False):
        raise ValueError("teacher regression requires complete train-only labels")
    labels = np.asarray(episode["teacher_S"], dtype=np.float64)
    valid = np.asarray(episode["teacher_valid"])
    identifiable = np.asarray(episode["teacher_identifiable"])
    if (labels.shape != (length,) or valid.shape != labels.shape or identifiable.shape != labels.shape
            or valid.dtype.kind != "b" or identifiable.dtype.kind != "b"):
        raise ValueError("teacher labels and boolean validity/identifiability masks must align")
    if np.isinf(labels).any():
        raise ValueError("teacher labels cannot contain infinity")
    statuses = _statuses(episode, length)
    count = Counter(total_rows=length)
    eligible = valid & identifiable & np.isfinite(labels)
    failed = np.zeros(length, dtype=bool)
    for row, status in enumerate(statuses):
        name = status["status"]
        count["status_"+name] += 1
        count["candidate_failures"] += int(status.get("failures", 0))
        if name == "unidentifiable" and identifiable[row]:
            raise ValueError("unidentifiable teacher status contradicts mask")
        if valid[row] and (not identifiable[row] or not np.isfinite(labels[row])):
            raise ValueError("valid teacher must be finite and identifiable")
        failed[row] = name == "failed" or (name != "unidentifiable" and not valid[row])
        if name == "failed":
            eligible[row] = False
        if name == "budget_limited" and not allow_budget_limited_teacher:
            eligible[row] = False
    count["unidentifiable_rows"] = count["status_unidentifiable"]
    count["unidentified_mask_rows"] = int((~identifiable).sum())
    count["failed_rows"] = int(failed.sum())
    count["included_rows"] = int(eligible.sum())
    count["excluded_rows"] = length-count["included_rows"]
    if reject_failed_teacher and failed.any():
        raise ValueError(f"failed teacher rows refuse training: {int(failed.sum())}; counts={dict(count)}")
    return np.flatnonzero(eligible), count


class TeacherDataset(Dataset):
    """Only case metadata/prefix offsets persist; LRU holds at most cache_cases.

    No 24-million-row list or history tensor is built. The at-most120 row mask
    is reconstructed inside the bounded case cache. Each history stays inside
    its case and collection generation.
    """
    def __init__(self, catalog, scaler, split="train", points=60, maximum_generation=0,
                 *, cache_cases=2, reject_failed_teacher=True, allow_budget_limited_teacher=True):
        if split != "train":
            raise ValueError("TeacherDataset is train-only; validation/test need no teacher dataset")
        if isinstance(points, bool) or points != 60:
            raise ValueError("this experiment requires exactly60 history rows")
        if isinstance(cache_cases, bool) or not isinstance(cache_cases, int) or cache_cases < 1:
            raise ValueError("cache_cases must be a positive bounded case count")
        transform(np.zeros((1, 19)), scaler)
        self.catalog, self.scaler, self.points = catalog, scaler, points
        self.cache_cases = cache_cases
        self.reject_failed_teacher = reject_failed_teacher
        self.allow_budget_limited_teacher = allow_budget_limited_teacher
        self.refs, self.offsets, self.cache = [], [0], OrderedDict()
        self.counts = Counter()
        seen = set()
        digest = hashlib.sha256(fingerprint(dict(schema=SCHEMA, points=points, startup=HISTORY_STARTUP)).encode())
        for ref in catalog.iter_refs(split="train", maximum_generation=maximum_generation):
            ref = dict(ref)
            if ref.get("split") != "train" or int(ref.get("generation", 0)) > maximum_generation:
                raise ValueError("catalog yielded an ineligible split/generation")
            key = (str(ref["case_id"]), int(ref.get("generation", 0)))
            if key in seen:
                raise ValueError("duplicate case/generation in train catalog")
            seen.add(key)
            episode = self._read(ref)
            rows, counts = self._eligible(episode)
            self.counts.update(counts)
            digest.update(fingerprint({k: ref.get(k) for k in ("case_id", "split", "generation", "sha256", "identity")}).encode())
            if len(rows):
                self.refs.append(ref)
                self.offsets.append(self.offsets[-1]+len(rows))
            del episode, rows
        if not self.offsets[-1]:
            raise ValueError("no finite identifiable train teacher rows")
        self.fingerprint = digest.hexdigest()
        self.counts["cases_with_samples"] = len(self.refs)

    def _read(self, ref):
        if ref.get("sha256") and sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("catalog episode digest changed")
        episode = load_episode(ref["path"])
        if (episode_key(episode) != (str(ref["case_id"]), int(ref.get("generation", 0)))
                or episode.get("split") != "train"):
            raise ValueError("saved episode identity differs from train catalog")
        return episode

    def _eligible(self, episode):
        return teacher_rows(episode, reject_failed_teacher=self.reject_failed_teacher,
                            allow_budget_limited_teacher=self.allow_budget_limited_teacher)

    def _case(self, case_index):
        if case_index in self.cache:
            self.cache.move_to_end(case_index)
            return self.cache[case_index]
        episode = self._read(self.refs[case_index])
        rows, _ = self._eligible(episode)
        if len(rows) != self.offsets[case_index+1]-self.offsets[case_index]:
            raise ValueError("teacher eligibility changed since catalog indexing")
        values = transform(episode["features"], self.scaler).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("features cannot be represented as finite float32")
        self.cache[case_index] = episode, rows, values
        while len(self.cache) > self.cache_cases:
            self.cache.popitem(last=False)
        return self.cache[case_index]

    def __len__(self):
        return self.offsets[-1]

    def _locate(self, index):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError("teacher sample index out of range")
        case_index = bisect_right(self.offsets, int(index))-1
        episode, rows, values = self._case(case_index)
        return episode, int(rows[int(index)-self.offsets[case_index]]), values

    def __getitem__(self, index):
        episode, row, values = self._locate(index)
        t = row*50
        position_error = np.linalg.norm(episode["states"][t, :3]-episode["reference"][t, :3])
        return {"history": torch.from_numpy(history_window(values, row, self.points).astype(np.float32)),
                "teacher_S": torch.tensor(float(episode["teacher_S"][row]), dtype=torch.float64),
                "prestate_position_error_m": torch.tensor(float(position_error), dtype=torch.float64)}

    def context(self, index):
        episode, row, _ = self._locate(index)
        return dict(case_id=episode_key(episode)[0], generation=episode_key(episode)[1], row_index=row,
                    t_TCG=row*50, history=history_reference(row, self.points))


class CaseBatchSampler:
    """At most one case's row permutation is materialized at a time."""
    def __init__(self, dataset, batch_size, generator):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dataset, self.batch_size, self.generator = dataset, batch_size, generator

    def __iter__(self):
        for case_index in torch.randperm(len(self.dataset.refs), generator=self.generator).tolist():
            offset = self.dataset.offsets[case_index]
            size = self.dataset.offsets[case_index+1]-offset
            order = torch.randperm(size, generator=self.generator).tolist()
            for start in range(0, size, self.batch_size):
                yield [offset+value for value in order[start:start+self.batch_size]]

    def __len__(self):
        return sum(math.ceil((b-a)/self.batch_size) for a, b in zip(self.dataset.offsets[:-1], self.dataset.offsets[1:]))




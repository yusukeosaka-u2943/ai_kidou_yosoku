"""Lazy whole-case datasets; no optimal-S labels or sample-sized index tables."""
from __future__ import annotations

from collections import OrderedDict
import math
import hashlib

import numpy as np
import torch
from torch.utils.data import Dataset

from . import SCHEMA
from .features import FEATURE_NAMES, finite, transform, history_window, HISTORY_STARTUP
from .io import fingerprint, load_episode, sha256


FORBIDDEN_LABEL_FIELDS = {"actions", "teacher_S", "teacher_actions", "behavior_actions", "candidates"}


def episode_key(episode):
    return str(episode.get("case_id", episode["id"])), int(episode.get("generation", 0))


def validate_episode(episode, points=60):
    """Validate one complete episode, not an entire corpus in memory."""
    if episode.get("schema") != SCHEMA or not episode.get("complete"):
        raise ValueError("complete current-schema episode required")
    if FORBIDDEN_LABEL_FIELDS.intersection(episode):
        raise ValueError("optimal-S/legacy label fields are not accepted")
    split, generation = episode.get("split"), episode.get("generation")
    if split not in ("train", "validation", "test") or not isinstance(generation, int) or generation < 0:
        raise ValueError("explicit split and nonnegative generation required")
    if generation and split != "train":
        raise ValueError("self-rollout data must be train only")
    if points < 1 or int(points) != points:
        raise ValueError("positive history points required")
    rows = finite(episode["features"], "episode features")
    if rows.ndim != 2 or rows.shape[1] != len(FEATURE_NAMES) or len(rows) < 2:
        raise ValueError("features must have shape [intervals+1,19]")
    intervals = len(rows) - 1
    times, decisions = np.asarray(episode["times"]), np.asarray(episode["decision_times"])
    if (not np.issubdtype(times.dtype, np.integer) or not np.array_equal(times, np.arange(intervals + 1))
            or not np.issubdtype(decisions.dtype, np.integer)
            or not np.array_equal(decisions, np.arange(intervals))):
        raise ValueError("states and every one-second decision must align from t=0")
    if finite(episode["applied_S"], "applied S").shape != (intervals,):
        raise ValueError("actual applied S must align with integration intervals")
    for name in ("states", "reference"):
        if finite(episode[name], name).shape != (intervals + 1, 6):
            raise ValueError("DTM and NRL require all aligned SI state endpoints")
    case = episode.get("case", {})
    if case.get("id") != episode.get("case_id") or case.get("split") != split:
        raise ValueError("missing or mismatched propagation case")
    expected_kind = "initial_S1" if generation == 0 else "self_rollout"
    if episode.get("collection_kind") != expected_kind or not episode.get("native_identity"):
        raise ValueError("collection/native identity missing or inconsistent")
    if generation == 0 and not np.all(np.asarray(episode["applied_S"]) == 1.):
        raise ValueError("initial collection must apply S=1, never an imitation label")
    if episode.get("history_startup") != HISTORY_STARTUP:
        raise ValueError("history startup contract mismatch")
    return episode


def validate_episodes(episodes, points=60):
    """Compatibility iterator. Validation never materializes the input iterable."""
    seen, splits, count = set(), {}, 0
    for episode in episodes:
        validate_episode(episode, points)
        key = episode_key(episode)
        if key in seen or (key[0] in splits and splits[key[0]] != episode["split"]):
            raise ValueError("duplicate episode or case crosses splits")
        seen.add(key); splits[key[0]] = episode["split"]; count += 1
        yield episode
    if not count:
        raise ValueError("at least one episode is required")


def dataset_fingerprint(catalog, points=60, maximum_generation=0):
    """Training/selection provenance only; test files are never opened or hashed."""
    digest = hashlib.sha256(fingerprint(dict(schema=SCHEMA, points=points,
                    history_startup=HISTORY_STARTUP, maximum_generation=maximum_generation)).encode())
    for split in ("train", "validation"):
        generation = maximum_generation if split == "train" else 0
        for ref in catalog.iter_refs(split=split, maximum_generation=generation):
            digest.update(fingerprint({k: ref.get(k) for k in
                ("case_id", "generation", "split", "sha256", "intervals", "native_identity")}).encode())
    return digest.hexdigest()


class PositionDataset(Dataset):
    """Only compact per-episode offsets and a bounded decoded-case cache are held.

    No teacher labels are read. Each item is a causal history and an integer
    index for current DTM state -> next NRL position local-loss context.
    """
    def __init__(self, catalog, scaler, split, points=60, maximum_generation=0, *, cache_cases=8):
        if split not in ("train", "validation"):
            raise ValueError("test cannot enter weight update/model selection datasets")
        if maximum_generation < 0 or points < 1 or cache_cases < 1:
            raise ValueError("invalid generation, history length or cache bound")
        self.split, self.points, self.scaler = split, int(points), scaler
        self.maximum_generation, self.cache_cases = maximum_generation, int(cache_cases)
        transform(np.zeros((1, len(FEATURE_NAMES))), scaler)
        # Each case metadata record is O(1); no per-second tuple list is created.
        self.refs = []
        seen = set()
        for ref in catalog.iter_refs(split=split, maximum_generation=maximum_generation):
            key = (ref["case_id"], ref["generation"])
            if key in seen or ref["split"] != split or (ref["generation"] and split != "train"):
                raise ValueError("duplicate or cross-split catalog reference")
            if ref["intervals"] < 1 or ref["rows"] != ref["intervals"] + 1:
                raise ValueError("invalid catalog interval counts")
            seen.add(key)
            self.refs.append({k: ref[k] for k in ("case_id", "generation", "split", "path", "sha256",
                                                   "rows", "intervals", "native_identity", "collection_kind")})
        self.offsets = np.empty(len(self.refs) + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(np.fromiter((r["intervals"] for r in self.refs), dtype=np.int64,
                             count=len(self.refs)), out=self.offsets[1:])
        self._cache = OrderedDict()
        if not len(self):
            raise ValueError("empty position-loss dataset")

    def __len__(self):
        return int(self.offsets[-1])

    def locate(self, index):
        index = int(index)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        case_index = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return case_index, index - int(self.offsets[case_index])

    def _episode(self, case_index):
        if case_index in self._cache:
            self._cache.move_to_end(case_index)
            return self._cache[case_index]
        ref = self.refs[case_index]
        if sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("collected episode content changed since catalog registration")
        episode = validate_episode(load_episode(ref["path"]), self.points)
        for key in ("case_id", "split", "generation", "native_identity", "collection_kind"):
            if episode[key] != ref[key]:
                raise ValueError("episode/catalog identity mismatch: " + key)
        if len(episode["features"]) != ref["rows"]:
            raise ValueError("episode/catalog rows mismatch")
        features = transform(episode["features"], self.scaler).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError("standardized features overflow float32")
        self._cache[case_index] = (episode, features)
        while len(self._cache) > self.cache_cases:
            self._cache.popitem(last=False)
        return episode, features

    def __getitem__(self, index):
        i, t = self.locate(index)
        _, features = self._episode(i)
        return torch.from_numpy(history_window(features, t, self.points)), int(index)

    def context(self, index):
        i, t = self.locate(index)
        episode, _ = self._episode(i)
        return dict(case=episode["case"], native_identity=episode["native_identity"],
                    t_TCG=int(episode["times"][t]), state_si=episode["states"][t].copy(),
                    reference_position_next_m=episode["reference"][t + 1, :3].copy())


class CaseBatchSampler:
    """Shuffle O(cases) indices and O(intervals-per-case) rows, never all samples."""
    def __init__(self, dataset, batch_size, generator):
        if batch_size < 1:
            raise ValueError("positive batch size required")
        self.dataset, self.batch_size, self.generator = dataset, int(batch_size), generator

    def __iter__(self):
        for i in torch.randperm(len(self.dataset.refs), generator=self.generator).tolist():
            start, end = int(self.dataset.offsets[i]), int(self.dataset.offsets[i + 1])
            order = torch.randperm(end - start, generator=self.generator).tolist()
            for j in range(0, len(order), self.batch_size):
                yield [start + k for k in order[j:j + self.batch_size]]

    def __len__(self):
        return sum(math.ceil(r["intervals"] / self.batch_size) for r in self.dataset.refs)

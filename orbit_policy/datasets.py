"""Whole-case history datasets; windows never cross cases or episode generations."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import SCHEMA
from .features import FEATURE_NAMES, finite, transform, history_window, HISTORY_STARTUP
from .io import fingerprint


def episode_key(episode):
    return str(episode.get("case_id", episode["id"])), str(episode.get("generation", 0))


def validate_episodes(episodes, points):
    if not episodes:
        raise ValueError("at least one episode is required")
    group_split, seen = {}, set()
    result = []
    for episode in episodes:
        if episode.get("schema") != SCHEMA:
            raise ValueError("episode schema differs from the absolute-S experiment")
        split = episode.get("split")
        if split not in ("train", "validation", "test"):
            raise ValueError("explicit whole-case split required")
        key = episode_key(episode)
        if key in seen:
            raise ValueError("duplicate case/generation episode")
        seen.add(key)
        if key[0] in group_split and group_split[key[0]] != split:
            raise ValueError("the same case crosses train/validation/test splits")
        group_split[key[0]] = split
        rows = finite(episode["features"], "episode features")
        if rows.ndim != 2 or rows.shape[1] != len(FEATURE_NAMES):
            raise ValueError("episode features must have shape [time,19]")
        indices = np.asarray(episode["decision_times"])
        labels = finite(episode["actions"], "absolute S labels")
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or len(indices) == 0:
            raise ValueError("nonempty integer decision times required")
        if labels.shape != indices.shape or np.any(np.diff(indices) <= 0):
            raise ValueError("labels and strictly increasing decision times must align")
        if indices[0] < 0 or indices[-1] >= len(rows) - 1:
            raise ValueError("decision window crosses episode boundary or lacks next endpoint")
        result.append(episode)
    return result


def dataset_fingerprint(episodes, points):
    """Include actual history and labels, not paths or case names alone."""
    digest = hashlib.sha256(fingerprint({"schema": SCHEMA, "points": points,
                                         "history_startup": HISTORY_STARTUP}).encode())
    for episode in episodes:
        digest.update(fingerprint({"key": list(episode_key(episode)), "split": episode["split"],
                                   "case": episode.get("case"), "continuation_id": episode.get("continuation_id")}).encode())
        for name, dtype in (("features", "<f8"), ("decision_times", "<i8"), ("actions", "<f8"), ("states", "<f8"), ("reference", "<f8")):
            array = np.ascontiguousarray(episode[name], dtype=dtype)
            digest.update(fingerprint({"array": name, "shape": array.shape, "dtype": dtype}).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


class PositionDataset(Dataset):
    """Compact persistent episode rows reconstruct causal histories on demand.

    states[t], t, case and reference[t+1,:3] are the local physical-loss context.
    Teacher actions remain diagnostic; they are never training targets here.
    """
    def __init__(self, episodes, scaler, split, points=60):
        validate_episodes(episodes, points)
        if split not in ("train", "validation"):
            raise ValueError("test cannot enter a weight update/selection dataset")
        self.episodes = [e for e in episodes if e["split"] == split]
        self.points, self.rows = points, []
        self.features = [transform(e["features"], scaler).astype(np.float32) for e in self.episodes]
        for i,e in enumerate(self.episodes):
            if e.get("case", {}).get("id") != e["case_id"] or e["case"]["split"] != split:
                raise ValueError("missing/mismatched saved propagation case")
            if (np.asarray(e["states"]).shape != (len(e["features"]),6)
                    or np.asarray(e["reference"]).shape != (len(e["features"]),6)):
                raise ValueError("local position-loss state/reference is missing")
            for t in e["decision_times"]:
                self.rows.append((i,int(t)))
        if not self.rows:
            raise ValueError("empty position-loss dataset")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        i,t=self.rows[index]
        return torch.from_numpy(history_window(self.features[i],t,self.points)), index

    def context(self,index):
        i,t=self.rows[index];e=self.episodes[i]
        manifest=e["native_manifests"][-1]
        native_id = fingerprint({k:manifest.get(k) for k in (
            "exe_sha256","input_sha256","resources","initial_state_si","epoch_utc","transport_provenance")})
        return dict(case=e["case"],native_identity=native_id,t_TCG=t,state_si=e["states"][t].copy(),
                    reference_position_next_m=e["reference"][t+1,:3].copy())


class CaseBatchSampler:
    """Shuffle cases and rows within cases, retaining every training sample.

    Case-local batches amortize Fortran process initialization. Both compared
    networks use exactly the same batching contract and random seed.
    """
    def __init__(self,dataset,batch_size,generator):
        self.batch_size,self.generator=batch_size,generator
        self.groups={}
        for index,(i,t) in enumerate(dataset.rows):
            self.groups.setdefault(dataset.episodes[i]["case_id"],[]).append(index)

    def __iter__(self):
        groups=list(self.groups.values())
        for i in torch.randperm(len(groups),generator=self.generator).tolist():
            group=groups[i]
            order=torch.randperm(len(group),generator=self.generator).tolist()
            for start in range(0,len(order),self.batch_size):
                yield [group[j] for j in order[start:start+self.batch_size]]

    def __len__(self):
        return sum((len(g)+self.batch_size-1)//self.batch_size for g in self.groups.values())

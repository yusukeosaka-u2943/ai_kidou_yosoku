"""Lazy train-only teacher and position-response data with bounded case-local sampling."""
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
from .blocks import block_for_case
from .features import FEATURE_NAMES, finite, transform, history_window, history_reference, HISTORY_STARTUP
from .io import fingerprint, load_episode, sha256, decode_teacher_status
from .position_response import validate_position_response, RESPONSE_KEYS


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
    validate_position_response(episode)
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
    validate_position_response(episode)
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
                 *, cache_cases=2, prefetch_blocks=0, reject_failed_teacher=True, allow_budget_limited_teacher=True):
        if split != "train":
            raise ValueError("TeacherDataset is train-only; validation/test need no teacher dataset")
        from .block_data import BlockCatalogView
        if not isinstance(catalog,BlockCatalogView):raise ValueError("v4 TeacherDataset requires a current-block-only catalog view")
        if catalog.maximum_generation!=maximum_generation:raise ValueError("dataset and block view generation mismatch")
        self.training_block=catalog.block_id

        if isinstance(points, bool) or points != 60:
            raise ValueError("this experiment requires exactly60 history rows")
        if isinstance(cache_cases, bool) or not isinstance(cache_cases, int) or cache_cases < 1:
            raise ValueError("cache_cases must be a positive bounded case count")
        transform(np.zeros((1, 19)), scaler)
        self.catalog, self.scaler, self.points = catalog, scaler, points
        if prefetch_blocks != 0:raise ValueError('array prefetch is disabled; prefetch_blocks must be0')
        self.cache_cases = cache_cases
        self.prefetch_blocks=0
        self.blocks=OrderedDict()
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
            if ref.get("block_id")!=self.training_block:raise ValueError("previous/future block cannot enter current dataset")
            key = (str(ref["case_id"]), int(ref.get("generation", 0)))
            if key in seen:
                raise ValueError("duplicate case/generation in train catalog")
            seen.add(key)
            episode = self._read(ref)
            rows, counts = self._eligible(episode)
            self.counts.update(counts)
            digest.update(fingerprint({k: ref.get(k) for k in ("case_id", "split", "generation", "sha256", "identity")}).encode())
            if len(rows):
                block=ref.get('block_id') or episode.get('block_id')
                if block is None and isinstance(episode.get('case'),dict):block=block_for_case(episode['case'])
                if block is None:
                    if hasattr(catalog,'artifacts'):raise ValueError('production episode has no split-local storage block')
                    block='train-fixture'
                if not str(block).startswith('train-'):raise ValueError('training reference is outside train storage blocks')
                ref['block_id']=block
                self.blocks.setdefault(block,[]).append(len(self.refs))
                self.refs.append(ref)
                self.offsets.append(self.offsets[-1]+len(rows))
            del episode, rows
        if not self.offsets[-1]:
            raise ValueError("no finite identifiable train teacher rows")
        self.fingerprint = digest.hexdigest()
        self.counts["cases_with_samples"] = len(self.refs)

    def _read(self, ref):
        if hasattr(self.catalog,'load'):
            episode=self.catalog.load(ref)
        else:
            if ref.get("artifact_id") and hasattr(self.catalog,'artifacts'):
                path=self.catalog.artifacts.resolve(ref['artifact_id'],ref.get('sha256'))
            else:path=ref['path']
            if ref.get("sha256") and sha256(path)!=ref['sha256']:raise ValueError('catalog episode digest changed')
            episode=load_episode(path,store=self.catalog.artifacts) if hasattr(self.catalog,'artifacts') else load_episode(path)
        if (episode_key(episode) != (str(ref["case_id"]), int(ref.get("generation", 0)))
                or episode.get("split") != "train" or episode.get("block_id")!=self.training_block):
            raise ValueError("saved episode identity differs from train catalog")
        return episode

    def _eligible(self, episode):
        return teacher_rows(episode, reject_failed_teacher=self.reject_failed_teacher,
                            allow_budget_limited_teacher=self.allow_budget_limited_teacher)

    def _case(self, case_index):
        if case_index in self.cache:
            record=self.refs[case_index]
            if record.get('artifact_id') and hasattr(self.catalog,'artifacts'):
                # Re-check primary availability even while an already verified case is cached.
                self.catalog.artifacts.resolve(record['artifact_id'],record.get('sha256'),verify=False)
            self.cache.move_to_end(case_index)
            descriptor=self.cache[case_index][0].get('reference_descriptor')
            if descriptor is not None and hasattr(self.catalog,'artifacts'):
                self.catalog.artifacts.resolve(descriptor['artifact_id'],expected_hash=descriptor['sha256'],verify=False)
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
        result = {"history": torch.from_numpy(history_window(values, row, self.points).astype(np.float32)),
                  "teacher_S": torch.tensor(float(episode["teacher_S"][row]), dtype=torch.float64),
                  "prestate_position_error_m": torch.tensor(float(position_error), dtype=torch.float64)}
        # Response observations are loss targets; never append them to history.
        for key in RESPONSE_KEYS:
            value = np.asarray(episode[key][row])
            result[key] = torch.from_numpy(value.copy())
        return result

    def context(self, index):
        episode, row, _ = self._locate(index)
        return dict(case_id=episode_key(episode)[0], generation=episode_key(episode)[1], row_index=row,
                    t_TCG=row*50, history=history_reference(row, self.points),
                    block_id=episode.get("block_id",self.refs[bisect_right(self.offsets,int(index))-1]["block_id"]))


class CaseBatchSampler:
    """Visit every eligible sample in the current block once per phase epoch.

    Cursor state belongs to the same optimizer/RNG commit. The trainer commits
    only completed epochs; interruption rolls the entire uncommitted epoch back
    to last.pt, avoiding a cursor ahead of model weights. Standalone state APIs
    support exact helper-level continuation at a jointly committed batch.
    """
    VERSION='block-case-sampler-v2'
    def __init__(self,dataset,batch_size,generator):
        if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:raise ValueError('batch_size must be positive')
        self.dataset,self.batch_size,self.generator=dataset,batch_size,generator
        self.blocks=OrderedDict()
        for index,ref in enumerate(dataset.refs):
            self.blocks.setdefault(ref.get('block_id','train-fixture'),[]).append(index)
        self.identity=fingerprint(dict(refs=[{k:r.get(k) for k in ('case_id','generation','block_id','artifact_id','sha256')} for r in dataset.refs],offsets=dataset.offsets))
        self.completed_epochs=0;self.active=False
        self.block_order=[];self.block_cursor=0;self.case_order=[];self.case_cursor=0;self.row_order=[];self.row_cursor=0

    def _begin(self):
        names=sorted(self.blocks)
        self.block_order=[names[i] for i in torch.randperm(len(names),generator=self.generator).tolist()]
        self.block_cursor=0;self.case_order=[];self.case_cursor=0;self.row_order=[];self.row_cursor=0;self.active=True

    def __iter__(self):
        if not self.active:self._begin()
        while self.block_cursor<len(self.block_order):
            block=self.block_order[self.block_cursor]
            if not self.case_order:
                indexes=self.blocks[block]
                self.case_order=[indexes[i] for i in torch.randperm(len(indexes),generator=self.generator).tolist()]
                self.case_cursor=0
            while self.case_cursor<len(self.case_order):
                case_index=self.case_order[self.case_cursor]
                offset=self.dataset.offsets[case_index]
                size=self.dataset.offsets[case_index+1]-offset
                if not self.row_order:
                    self.row_order=torch.randperm(size,generator=self.generator).tolist();self.row_cursor=0
                while self.row_cursor<size:
                    start=self.row_cursor;self.row_cursor=min(size,start+self.batch_size)
                    yield [offset+i for i in self.row_order[start:self.row_cursor]]
                self.row_order=[];self.row_cursor=0;self.case_cursor+=1
            self.case_order=[];self.case_cursor=0;self.block_cursor+=1
        self.active=False;self.completed_epochs+=1
        self.block_order=[];self.block_cursor=0;self.case_order=[];self.case_cursor=0;self.row_order=[];self.row_cursor=0

    def __len__(self):
        return sum(math.ceil((b-a)/self.batch_size) for a,b in zip(self.dataset.offsets[:-1],self.dataset.offsets[1:]))

    def state_dict(self):
        return dict(version=self.VERSION,dataset_identity=self.identity,batch_size=self.batch_size,
            generator_state=self.generator.get_state().clone(),completed_epochs=self.completed_epochs,active=self.active,
            block_order=list(self.block_order),block_cursor=self.block_cursor,case_order=list(self.case_order),
            case_cursor=self.case_cursor,row_order=list(self.row_order),row_cursor=self.row_cursor)

    def load_state_dict(self,state):
        if state.get('version')!=self.VERSION or state.get('dataset_identity')!=self.identity or state.get('batch_size')!=self.batch_size:
            raise ValueError('sampler schema/dataset/batch checkpoint mismatch')
        if not isinstance(state.get('completed_epochs'),int) or state['completed_epochs']<0 or not isinstance(state.get('active'),bool):raise ValueError('invalid sampler epoch state')
        active=state['active'];names=state['block_order'];bc=state['block_cursor'];cases=state['case_order'];cc=state['case_cursor'];rows=state['row_order'];rc=state['row_cursor']
        if active:
            if len(names)!=len(self.blocks) or set(names)!=set(self.blocks) or len(set(names))!=len(names) or not 0<=bc<len(names):raise ValueError('sampler block order/cursor mismatch')
            members=self.blocks[names[bc]]
            if cases and (len(cases)!=len(members) or set(cases)!=set(members) or not 0<=cc<len(cases)):raise ValueError('sampler case permutation/cursor mismatch')
            if rows:
                if not cases:raise ValueError('sampler rows without current case')
                case=cases[cc];size=self.dataset.offsets[case+1]-self.dataset.offsets[case]
                if len(rows)!=size or set(rows)!=set(range(size)) or not 0<=rc<=size:raise ValueError('sampler row permutation/cursor mismatch')
            elif rc:raise ValueError('sampler row cursor without permutation')
        elif names or bc or cases or cc or rows or rc:raise ValueError('inactive sampler retains uncommitted cursors')
        self.generator.set_state(state['generator_state'])
        self.completed_epochs=state['completed_epochs'];self.active=active
        self.block_order=list(names);self.block_cursor=bc;self.case_order=list(cases);self.case_cursor=cc;self.row_order=list(rows);self.row_cursor=rc

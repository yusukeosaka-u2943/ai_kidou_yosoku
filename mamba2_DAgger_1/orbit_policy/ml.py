"""Explicit teacher-S autograd learning; validation selects by rollout meters.

User-selected A regresses
train-only teacher S with detached sample weights. No physical loss gradient,
Fortran call, finite difference, or teacher validation dataset exists here.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.metadata
import hashlib
import math
import os
from pathlib import Path
import platform
import random
import time
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import SCHEMA
from .datasets import TeacherDataset, CaseBatchSampler
from .contracts import ensure_output_path
from .features import FEATURE_NAMES, FEATURE_UNITS, fit_scaler, transform
from .io import fingerprint, read_json, sha256, write_json
from .losses import require_loss_configuration, teacher_regression_loss
from .models import SignedSPolicy, architecture

TARGET = "absolute_signed_S"
CHECKPOINT_VERSION = 2


def source_fingerprints():
    here = Path(__file__).parent
    return {name: sha256(here/name) for name in ("models.py", "ml.py", "datasets.py", "features.py", "losses.py")}


def environment_report():
    packages = {}
    for name in ("torch", "numpy", "mamba-ssm", "causal-conv1d", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(os=platform.platform(), python=platform.python_version(), packages=packages,
                cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())


def _seed(config):
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _device(config, *, official=False):
    requested = config.get("device", "auto")
    requested = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    if official and device.type != "cuda":
        raise RuntimeError("official Mamba2 requires CUDA")
    return device


def _optimizer(model, config):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if getattr(parameter, "_no_weight_decay", False) or name.endswith("bias") else decay).append(parameter)
    lr, wd = float(config.get("learning_rate", 1e-3)), float(config.get("weight_decay", 1e-4))
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(wd) or wd < 0:
        raise ValueError("AdamW requires positive finite learning rate and nonnegative finite weight decay")
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.}], lr=lr)


def _atomic_torch_save(path, checkpoint):
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        with temporary.open("xb") as handle:
            torch.save(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rng_state():
    state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": [state[0], state[1].tolist(), *state[2:]],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng_state(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    saved = state["numpy"]
    np.random.set_state((saved[0], np.asarray(saved[1], dtype=np.uint32), *saved[2:]))
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("saved CUDA RNG device configuration differs")
        torch.cuda.set_rng_state_all(state["cuda"])


def _model_architecture(kind, config, points):
    if kind != "mamba2" or points != 60:
        raise ValueError("only the frozen 60x19 Mamba2 policy is supported")
    return dict(kind=kind, history_points=points, feature_count=19, mamba2=architecture(config))


def _make_policy(spec):
    if spec.get("kind") != "mamba2" or spec.get("history_points") != 60 or spec.get("feature_count") != 19:
        raise ValueError("checkpoint architecture must be frozen Mamba2 with60x19 history")
    return SignedSPolicy(spec["mamba2"], 19)


def _checkpoint_base(spec, scaler, data_id, config):
    training_config = deepcopy(config)
    training_config.get("model", {}).pop("resume_training", None)
    training_config.get("native", {}).pop("verified_resource_hashes", None)
    return dict(checkpoint_version=CHECKPOINT_VERSION, schema=SCHEMA, task="policy",
                architecture=spec, feature_names=FEATURE_NAMES, feature_units=FEATURE_UNITS,
                input_frame="common reference RTN of GCRF/TCG state", scaler_filename="scaler.json",
                scaler_fingerprint=scaler["fingerprint"], history_points=60,
                dataset_fingerprint=data_id, training_config_fingerprint=fingerprint(training_config),
                source_sha256=source_fingerprints(), output_semantics=TARGET, output_activation="linear",
                stateless_history=True, stateful_inference=False, update_interval_sec=50)


def _validate_resume_checkpoint(saved, base):
    if not isinstance(saved, dict):
        raise ValueError("checkpoint must be a mapping")
    for key, value in base.items():
        if fingerprint(saved.get(key)) != fingerprint(value):
            raise ValueError("resume checkpoint mismatch: "+key)
    for key in ("state_dict", "optimizer_state_dict", "rng_state", "sampler_rng_state", "sampler_state", "history", "epoch",
                "best_epoch", "best_validation_position_rmse_m", "stale_epochs", "validation_position_rmse_m"):
        if key not in saved:
            raise ValueError("checkpoint lacks resumable state: "+key)
    if len(saved["history"]) != saved["epoch"] or saved["stale_epochs"] < 0:
        raise ValueError("checkpoint epoch/history/early-stop mismatch")
    if any(not torch.isfinite(v).all() for v in saved["state_dict"].values()):
        raise ValueError("checkpoint has nonfinite model weights")


def _same_weights(left, right):
    return set(left) == set(right) and all(torch.equal(left[k], right[k]) for k in left)


def _fit(model, train_set, config, destination, checkpoint_base, *, validate, initial_checkpoint=None):
    """Explicit job implementation. Tests may use only a tiny CPU Linear model."""
    loss_config = require_loss_configuration(config)
    model_config = config["model"]
    destination = ensure_output_path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    best_path, last_path = destination/"best.pt", destination/"last.pt"
    summary_path = destination/"training_summary.json"
    epochs, patience, batch_size = (int(model_config.get(k, d)) for k, d in (("epochs", 100), ("patience", 10), ("batch_size", 64)))
    min_delta = float(model_config.get("min_delta", 0.))
    if min(epochs, patience, batch_size) < 1 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("epochs/patience/batch_size must be positive and min_delta[m] finite nonnegative")
    allow_resume = model_config.get("resume_training", True)
    if not isinstance(allow_resume, bool):
        raise ValueError("resume_training must be boolean")
    existing = any(p.exists() for p in (best_path, last_path, summary_path))
    if existing and not allow_resume:
        raise FileExistsError("preserve existing checkpoints; choose a new output directory")
    saved, best_saved = None, None
    if existing:
        # Best weights cannot substitute for missing current optimizer/RNG state.
        if not last_path.exists():
            raise ValueError("resume requires committed last.pt, not best.pt alone")
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        _validate_resume_checkpoint(saved, checkpoint_base)
        best_saved = saved.get("best_checkpoint")
        _validate_resume_checkpoint(best_saved, checkpoint_base)
        if (best_saved["epoch"] != saved["best_epoch"]
                or best_saved["validation_position_rmse_m"] != saved["best_validation_position_rmse_m"]):
            raise ValueError("committed best/last selection state differs")
        if summary_path.exists():
            summary = read_json(summary_path)
            if (not saved.get("training_complete") or not best_path.exists()
                    or summary.get("checkpoint_sha256") != sha256(best_path)
                    or summary.get("last_checkpoint_sha256") != sha256(last_path)
                    or summary.get("epochs_run") != saved["epoch"]
                    or summary.get("best_epoch") != saved["best_epoch"]):
                raise ValueError("completed summary/checkpoint commit differs")
            disk_best = torch.load(best_path, map_location="cpu", weights_only=True)
            _validate_resume_checkpoint(disk_best, checkpoint_base)
            if (disk_best["epoch"] != best_saved["epoch"]
                    or disk_best["validation_position_rmse_m"] != best_saved["validation_position_rmse_m"]
                    or not _same_weights(disk_best["state_dict"], best_saved["state_dict"])):
                raise ValueError("best weights differ from last's committed selection")
            return {**summary, "reused_completed": True, "resume_verified": True}
        # last.pt is the commit point; repair only this same-run best snapshot.
        if best_path.exists():
            disk_best = torch.load(best_path, map_location="cpu", weights_only=True)
            _validate_resume_checkpoint(disk_best, checkpoint_base)
        _atomic_torch_save(best_path, best_saved)
    official = checkpoint_base.get("architecture", {}).get("mamba2", {}).get("backend") == "official"
    device = _device(model_config, official=official)
    if saved is None and initial_checkpoint is not None:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        for key in ("schema", "architecture", "feature_names", "feature_units", "scaler_fingerprint", "source_sha256", "output_semantics"):
            if initial.get(key) != checkpoint_base.get(key):
                raise ValueError("previous-generation best incompatible: "+key)
        model.load_state_dict(initial["state_dict"], strict=True)
    model.to(device)
    optimizer = _optimizer(model, model_config)
    generator = torch.Generator().manual_seed(int(model_config.get("seed", 42)))
    sampler=CaseBatchSampler(train_set,batch_size,generator)
    loader=DataLoader(train_set,batch_sampler=sampler,num_workers=0)
    history, best, best_epoch, stale = [], math.inf, None, 0
    first_epoch, resumed_from, prior_elapsed = 1, None, 0.
    if saved is not None:
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        generator.set_state(saved["sampler_rng_state"])
        if not torch.equal(saved['sampler_state']['generator_state'],saved['sampler_rng_state']):raise ValueError('sampler RNG commit differs')
        sampler.load_state_dict(saved['sampler_state'])
        if sampler.active or sampler.completed_epochs!=saved['epoch']:raise ValueError('last checkpoint is not an atomic completed-epoch sampler commit')
        _restore_rng_state(saved["rng_state"])
        history = deepcopy(saved["history"])
        best = float(saved["best_validation_position_rmse_m"])
        best_epoch, stale = int(saved["best_epoch"]), int(saved["stale_epochs"])
        first_epoch, resumed_from = int(saved["epoch"])+1, int(saved["epoch"])
        prior_elapsed = float(saved.get("elapsed_training_sec", 0.))
    start = time.perf_counter()
    complete_at_restore = saved is not None and bool(saved.get("training_complete"))
    for epoch in (() if complete_at_restore else range(first_epoch, epochs+1)):
        model.train()
        total_loss, samples = 0., 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["history"].to(device))
            loss = teacher_regression_loss(prediction, batch["teacher_S"], batch["prestate_position_error_m"], loss_config)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite teacher-S regression loss")
            loss.backward()
            optimizer.step()
            size = len(batch["history"])
            total_loss += float(loss.detach())*size
            samples += size
        if samples != len(train_set):
            raise ValueError("case sampler did not visit every eligible teacher row")
        model.eval()
        with torch.no_grad():
            report = validate(model, device)
        if not isinstance(report, dict) or report.get("failures"):
            raise ValueError("validation failures refuse checkpoint selection")
        metric = float(report.get("validation_position_rmse_m", math.nan))
        if not math.isfinite(metric) or metric < 0:
            raise ValueError("validation requires finite nonnegative rollout position RMSE[m]")
        train_loss = total_loss/samples
        history.append(dict(epoch=epoch, train_S_regression_loss=train_loss,
                            validation_position_rmse_m=metric))
        improved = metric < best-min_delta
        if improved:
            best, best_epoch, stale = metric, epoch, 0
        else:
            stale += 1
        complete = epoch == epochs or stale >= patience
        state = {**deepcopy(checkpoint_base), "epoch": epoch,
                 "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                 "optimizer_state_dict": deepcopy(optimizer.state_dict()), "rng_state": _rng_state(),
                 "sampler_rng_state": generator.get_state(), "sampler_state":sampler.state_dict(), "history": deepcopy(history),
                 "loss_mode": loss_config["mode"], "train_S_regression_loss": train_loss,
                 "validation_position_rmse_m": metric, "selected_by": "validation_position_rmse_m_only",
                 "best_epoch": best_epoch, "best_validation_position_rmse_m": best,
                 "stale_epochs": stale, "training_complete": complete,
                 "elapsed_training_sec": prior_elapsed+time.perf_counter()-start}
        if improved:
            best_saved = deepcopy(state)
            _atomic_torch_save(best_path, best_saved)
        state["best_checkpoint"] = best_saved
        _atomic_torch_save(last_path, state)
        write_json(destination/"history.json", history)
        if stale >= patience:
            break
    if best_saved is None or not best_path.exists() or not last_path.exists():
        raise ValueError("training produced no validated checkpoint")
    summary = dict(checkpoint_path=str(best_path.resolve()), last_checkpoint_path=str(last_path.resolve()),
                   epochs_run=len(history), best_epoch=best_epoch, best_validation_position_rmse_m=best,
                   elapsed_training_sec=prior_elapsed+time.perf_counter()-start, device=str(device),
                   loss_mode=loss_config["mode"], optimizer="AdamW", train_samples=len(train_set),
                   teacher_counts=dict(getattr(train_set, "counts", {})), test_used_for_selection=False,
                   selected_by="validation_position_rmse_m_only",
                   gradient_scope="teacher-S autograd only; prestate position sample weights detached",
                   resume_unit="completed epoch; rollback model/optimizer/RNG/sampler together and replay any uncommitted epoch",
                   storage_blocks=len(sampler.blocks),all_train_blocks_per_epoch=True,
                   stateless_history=True, resumed_from_epoch=resumed_from, reused_completed=False,
                   resume_verified=saved is not None, training_complete=True,
                   checkpoint_sha256=sha256(best_path), last_checkpoint_sha256=sha256(last_path))
    write_json(summary_path, summary)
    return summary


class RawPolicy:
    """Current model inference on a raw60x19 history, preserving signed S."""
    def __init__(self, model, scaler, device):
        self.model, self.scaler, self.device = model, scaler, torch.device(device)
        self.points = int(scaler["history_points"])
        if self.points != 60:
            raise ValueError("policy requires60 history rows")

    def predict(self, raw_history):
        values = np.asarray(raw_history, dtype=np.float64)
        if values.shape != (60, 19):
            raise ValueError("policy requires raw[60,19] history")
        values = transform(values, self.scaler).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("history is not finite float32")
        self.model.eval()
        with torch.no_grad():
            result = float(self.model(torch.from_numpy(values[None]).to(self.device)).item())
        if not math.isfinite(result):
            raise FloatingPointError("policy produced nonfinite absolute S")
        return result

    __call__ = predict


def train_policies(catalog, config, out_dir, previous=None, maximum_generation=0, case_store=None):
    """Launch only after explicit loss selection; val rollout is external callback."""
    loss_config = require_loss_configuration(config)
    if case_store is None:
        raise ValueError("current-policy validation requires the persisted CaseStore")
    points = int(config.get("history_points", 60))
    kinds = config.get("model", {}).get("kinds", ["mamba2"])
    if kinds != ["mamba2"] or points != 60:
        raise ValueError("only model.kinds=['mamba2'] and60 history points are allowed")
    out_dir = ensure_output_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = out_dir/"scaler.json"
    scaler = (read_json(previous["scaler_path"]) if previous is not None else
              fit_scaler(catalog, points, float(config.get("rho_ref", 1e-12))))
    transform(np.zeros((1, 19)), scaler)
    if scaler_path.exists() and read_json(scaler_path) != scaler:
        raise ValueError("destination scaler differs from the frozen initial train scaler")
    if not scaler_path.exists():
        write_json(scaler_path, scaler)
    train = TeacherDataset(catalog, scaler, maximum_generation=maximum_generation,
                           cache_cases=config.get("storage",{}).get("cache_cases",2),
                           prefetch_blocks=config.get("storage",{}).get("prefetch_blocks",0),
                           reject_failed_teacher=loss_config.get("reject_failed_teacher", True),
                           allow_budget_limited_teacher=loss_config.get("allow_budget_limited_teacher", True))
    _seed(config["model"])
    spec = _model_architecture("mamba2", config["model"], points)
    # Persist scientific/operational training settings, never test trajectory identity.
    training_config = {k: config[k] for k in ("model", "loss", "history_points", "rho_ref", "native", "space_weather", "duration_sec", "update_interval_sec") if k in config}
    base = _checkpoint_base(spec, scaler, train.fingerprint, training_config)
    validation_digest = hashlib.sha256()
    for ref in catalog.iter_refs(split="validation", maximum_generation=0):
        validation_digest.update(fingerprint({k: ref.get(k) for k in ("case_id", "split", "generation", "sha256", "identity")}).encode())
    base["validation_data_fingerprint"] = validation_digest.hexdigest()
    base["maximum_generation"] = int(maximum_generation)
    base["initial_checkpoint_sha256"] = sha256(previous["mamba2"]) if previous else None
    from .evaluation import validate_policy
    def validate(model, device):
        return validate_policy(config, case_store, catalog, RawPolicy(model, scaler, device))
    summary = _fit(_make_policy(spec), train, config, out_dir/"mamba2", base, validate=validate,
                   initial_checkpoint=previous["mamba2"] if previous else None)
    result = dict(schema=SCHEMA, target=TARGET, scaler_path=str(scaler_path.resolve()),
                  dataset_fingerprint=train.fingerprint, models={"mamba2": summary},
                  mamba2=summary["checkpoint_path"])
    write_json(out_dir/"policies.json", result)
    return result


def _load_checkpoint(path, scaler_path=None):
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("schema") != SCHEMA or checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION
            or checkpoint.get("task") != "policy" or checkpoint.get("feature_names") != FEATURE_NAMES
            or checkpoint.get("feature_units") != FEATURE_UNITS or not checkpoint.get("stateless_history")
            or checkpoint.get("output_semantics") != TARGET or checkpoint.get("output_activation") != "linear"
            or checkpoint.get("history_points") != 60 or checkpoint.get("update_interval_sec") != 50):
        raise ValueError("checkpoint schema/history/features/absolute-S contract mismatch")
    if checkpoint.get("source_sha256") != source_fingerprints():
        raise ValueError("checkpoint neural/feature source differs from this implementation")
    scaler_path = Path(scaler_path) if scaler_path is not None else path.parent.parent/"scaler.json"
    scaler = read_json(scaler_path)
    transform(np.zeros((1, 19)), scaler)
    if scaler.get("fingerprint") != checkpoint.get("scaler_fingerprint") or scaler.get("history_points") != 60:
        raise ValueError("checkpoint differs from frozen scaler")
    return checkpoint, scaler


class PolicyPredictor(RawPolicy):
    """Frozen checkpoint inference; no training entry point or range transform."""
    def __init__(self, checkpoint, scaler_path=None, device=None):
        checkpoint_path = Path(checkpoint)
        metadata, scaler = _load_checkpoint(checkpoint_path, scaler_path)
        official = metadata["architecture"].get("mamba2", {}).get("backend") == "official"
        selected_device = _device({"device": device or ("cuda" if official else "cpu")}, official=official)
        model = _make_policy(metadata["architecture"]).to(selected_device)
        model.load_state_dict(metadata["state_dict"], strict=True)
        if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError("checkpoint has nonfinite model weights")
        model.eval()
        model.requires_grad_(False)
        super().__init__(model, scaler, selected_device)
        self.metadata, self.fingerprint = metadata, sha256(checkpoint_path)




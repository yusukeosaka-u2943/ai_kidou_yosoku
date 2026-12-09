"""Mixed teacher/position-response autograd with actual closed-loop validation.

PCHIP response targets reuse train teacher candidate costs; no simulator or
finite differences occur in a training batch. Position gradients approximate
the physical interval objective inside observed support, with explicit errors
outside it. Validation/test never fit an interpolator or teacher labels.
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
import re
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
from .losses import require_loss_configuration, mixed_position_teacher_loss
from .position_response import RESPONSE_SCHEMA
from .models import SignedSPolicy, architecture

TARGET = "absolute_signed_S"
CHECKPOINT_VERSION = 4


def source_fingerprints():
    here = Path(__file__).parent
    return {name: sha256(here/name) for name in ("models.py", "ml.py", "datasets.py", "features.py", "losses.py", "position_response.py", "block_data.py")}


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



FIRST_BLOCK = "train-00000"
NORMALIZATION_MODE = "first_block_initial_train_frozen"


def _scope_shape(scope):
    if not isinstance(scope,dict) or scope.get("mode")!="current_block_only":
        raise ValueError("explicit current-block-only training scope required; cumulative training forbidden")
    required={"mode","block_id","phase","normalization_source_block","previous_block","previous_phase"}
    if not required.issubset(scope):raise ValueError("training scope is missing explicit predecessor fields")
    value=deepcopy(scope)
    block=value.get("block_id")
    if not isinstance(block,str) or not re.fullmatch(r"train-[0-9]{5}",block):raise ValueError("invalid training block")
    phase=value.get("phase")
    if phase not in ("initial","post_dagger"):raise ValueError("invalid block training phase")
    if value.get("normalization_source_block")!=FIRST_BLOCK:raise ValueError("normalization must remain frozen from first block")
    index=int(block.split("-")[1])
    expected_previous=(block,"initial") if phase=="post_dagger" else ((f"train-{index-1:05d}","post_dagger") if index else (None,None))
    if (value.get("previous_block"),value.get("previous_phase"))!=expected_previous:
        raise ValueError("block handoff predecessor differs; cannot skip/replay another block")
    return value


def _training_scope(catalog,maximum_generation,scope,previous,config):
    from .block_data import BlockCatalogView
    scope=_scope_shape(scope)
    expected=0 if scope["phase"]=="initial" else 1
    if (not isinstance(catalog,BlockCatalogView) or catalog.block_id!=scope["block_id"]
            or catalog.maximum_generation!=expected or maximum_generation!=expected):
        raise ValueError("training requires an exact current-block catalog view and phase generations")
    settings=config.get("blockwise",{})
    if (settings.get("enabled") is not True or settings.get("normalization")!=NORMALIZATION_MODE
            or settings.get("replay_previous_blocks") is not False or settings.get("final_cumulative_training") is not False
            or settings.get("carry_optimizer") is not True):
        raise ValueError("blockwise no-replay/frozen-normalization/optimizer contract is required")
    if scope["previous_block"] is None:
        if previous is not None:raise ValueError("first block initial stage cannot silently reuse a checkpoint")
    else:
        if not isinstance(previous,dict) or not previous.get("mamba2") or not previous.get("scaler_path"):
            raise ValueError("matched previous-best model and frozen scaler are required")
        previous_scope=_scope_shape(previous.get("training_scope"))
        if (previous_scope["block_id"],previous_scope["phase"])!=(scope["previous_block"],scope["previous_phase"]):
            raise ValueError("previous policy result belongs to the wrong block/phase")
    return scope


def _normalization_contract(scaler):
    contract=scaler.get("normalization_contract")
    if (not isinstance(contract,dict) or contract.get("mode")!=NORMALIZATION_MODE
            or contract.get("source_block")!=FIRST_BLOCK or contract.get("source_phase")!="initial"
            or contract.get("source_generation")!=0 or not contract.get("source_data_fingerprint")):
        raise ValueError("scaler is not the frozen first-block initial train standardizer")
    return contract


def _prepare_frozen_scaler(catalog,config,scope,previous):
    if previous is None:
        if scope["block_id"]!=FIRST_BLOCK or scope["phase"]!="initial" or catalog.maximum_generation!=0:
            raise ValueError("only first-block initial train may fit a scaler")
        scaler=fit_scaler(catalog,60,float(config.get("rho_ref",1e-12)))
        scaler["normalization_contract"]=dict(mode=NORMALIZATION_MODE,source_block=FIRST_BLOCK,
            source_phase="initial",source_generation=0,source_data_fingerprint=catalog.data_identity(split="train",maximum_generation=0))
        scaler["fingerprint"]=fingerprint({k:v for k,v in scaler.items() if k!="fingerprint"})
    else:
        metadata,scaler=_load_checkpoint(previous["mamba2"],previous["scaler_path"])
        expected=_scope_shape(previous.get("training_scope"))
        if metadata.get("training_scope")!=expected:raise ValueError("previous policy result and actual best checkpoint scope differ")
    transform(np.zeros((1,19)),scaler)
    _normalization_contract(scaler)
    return scaler


def _validate_handoff_checkpoint(initial,base):
    if not isinstance(initial,dict) or initial.get("checkpoint_version")!=CHECKPOINT_VERSION:
        raise ValueError("previous best checkpoint version is incompatible")
    for key in ("schema","architecture","feature_names","feature_units","scaler_fingerprint","source_sha256",
                "output_semantics","loss_contract","teacher_search_contract","response_schema","propagation_contract",
                "blockwise_contract","normalization_contract"):
        if fingerprint(initial.get(key))!=fingerprint(base.get(key)):
            raise ValueError("previous block/phase best incompatible: "+key)
    target=_scope_shape(base.get("training_scope"));source=_scope_shape(initial.get("training_scope"))
    if (source["block_id"],source["phase"])!=(target["previous_block"],target["previous_phase"]):
        raise ValueError("best handoff source block/phase differs")
    if "state_dict" not in initial or "optimizer_state_dict" not in initial:
        raise ValueError("handoff requires matched best weights and optimizer state")
    if any(not torch.isfinite(value).all() for value in initial["state_dict"].values()):
        raise ValueError("nonfinite weights in previous best")
    return initial



def _apply_handoff(model,optimizer,initial):
    """Restore one jointly saved best snapshot, never mix best and last."""
    model.load_state_dict(initial["state_dict"],strict=True)
    optimizer.load_state_dict(initial["optimizer_state_dict"])


def _checkpoint_base(spec, scaler, data_id, config):
    training_config = deepcopy(config)
    training_config.get("model", {}).pop("resume_training", None)
    training_config.get("native", {}).pop("verified_resource_hashes", None)
    return dict(checkpoint_version=CHECKPOINT_VERSION, schema=SCHEMA, task="policy",
                training_scope=_scope_shape(config.get("training_scope")),
                blockwise_contract=deepcopy(config.get("blockwise")),
                normalization_contract=deepcopy(_normalization_contract(scaler)),
                architecture=spec, feature_names=FEATURE_NAMES, feature_units=FEATURE_UNITS,
                input_frame="common reference RTN of GCRF/TCG state", scaler_filename="scaler.json",
                scaler_fingerprint=scaler["fingerprint"], history_points=60,
                dataset_fingerprint=data_id, training_config_fingerprint=fingerprint(training_config),
                source_sha256=source_fingerprints(), output_semantics=TARGET, output_activation="linear",
                stateless_history=True, stateful_inference=False, update_interval_sec=50,
                loss_contract=deepcopy(config.get("loss")),
                teacher_search_contract=deepcopy(config.get("search")),
                response_schema=RESPONSE_SCHEMA,
                propagation_contract={"interval_TCG_sec":50,"sample_interval_sec":1,
                    "sampled_propagation":config.get("native",{}).get("sampled_propagation"),
                    "protocol":"constant-S-sampled-reset-v2"},
                position_gradient="autograd PCHIP of same-state teacher interval-MSE; approximate not exact Fortran")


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
    """Explicit real training job. Restricted units test helpers, never this fit loop."""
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
    initial = None
    if saved is None and initial_checkpoint is not None:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        _validate_handoff_checkpoint(initial,checkpoint_base)
    model.to(device)
    optimizer = _optimizer(model, model_config)
    if initial is not None:
        _apply_handoff(model,optimizer,initial)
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
            loss = mixed_position_teacher_loss(prediction, batch["teacher_S"], batch["prestate_position_error_m"], batch, loss_config)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite mixed position/teacher loss")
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
        history.append(dict(epoch=epoch, train_mixed_loss=train_loss,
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
                 "loss_mode": loss_config["mode"], "train_mixed_loss": train_loss,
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
                   gradient_scope="teacher-S autograd plus same-state position-MSE PCHIP autograd; alpha and response knots detached; no training Fortran",
                   resume_unit="completed epoch; rollback model/optimizer/RNG/sampler together and replay any uncommitted epoch",
                   storage_blocks=len(sampler.blocks),current_block_only_per_epoch=True,replay_previous_blocks=False,
                   training_scope=deepcopy(checkpoint_base["training_scope"]),normalization_contract=deepcopy(checkpoint_base["normalization_contract"]),
                   optimizer_handoff=bool(initial_checkpoint),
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


def train_policies(catalog, config, out_dir, previous=None, maximum_generation=0, case_store=None, training_scope=None):
    """Launch only after explicit loss selection; val rollout is external callback."""
    scope=_training_scope(catalog,maximum_generation,training_scope,previous,config)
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
    scaler = _prepare_frozen_scaler(catalog,config,scope,previous)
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
    training_config = {k: config[k] for k in ("model", "loss", "search", "history_points", "rho_ref", "native", "space_weather", "duration_sec", "update_interval_sec", "blockwise") if k in config}
    training_config["training_scope"]=deepcopy(scope)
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
                  dataset_fingerprint=train.fingerprint, models={"mamba2": summary},training_scope=deepcopy(scope),
                  normalization_contract=deepcopy(scaler["normalization_contract"]),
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
            or checkpoint.get("history_points") != 60 or checkpoint.get("update_interval_sec") != 50
            or checkpoint.get("response_schema") != RESPONSE_SCHEMA
            or checkpoint.get("loss_contract",{}).get("mode") != "mixed_position_teacher_surrogate_v1"
            or checkpoint.get("teacher_search_contract",{}).get("algorithm") != "brent_unbounded_v1"
            or checkpoint.get("propagation_contract",{}).get("sampled_propagation") is not True
            or checkpoint.get("propagation_contract",{}).get("protocol") != "constant-S-sampled-reset-v2"):
        raise ValueError("checkpoint schema/history/features/absolute-S contract mismatch")
    _scope_shape(checkpoint.get("training_scope"))
    if (checkpoint.get("blockwise_contract",{}).get("enabled") is not True or checkpoint.get("blockwise_contract",{}).get("replay_previous_blocks") is not False
            or checkpoint.get("blockwise_contract",{}).get("final_cumulative_training") is not False):raise ValueError("checkpoint must have a no-replay blockwise contract")
    if checkpoint.get("source_sha256") != source_fingerprints():
        raise ValueError("checkpoint neural/feature source differs from this implementation")
    scaler_path = Path(scaler_path) if scaler_path is not None else path.parent.parent/"scaler.json"
    scaler = read_json(scaler_path)
    transform(np.zeros((1, 19)), scaler)
    if scaler.get("fingerprint") != checkpoint.get("scaler_fingerprint") or scaler.get("history_points") != 60:
        raise ValueError("checkpoint differs from frozen scaler")
    if _normalization_contract(scaler)!=checkpoint.get("normalization_contract"):raise ValueError("checkpoint normalization provenance differs")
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




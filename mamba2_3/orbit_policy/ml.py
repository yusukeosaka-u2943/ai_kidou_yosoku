"""Position-distance Huber training with external finite-difference gradients.

Fortran is an external process. Central finite differences attach the local physical loss to output S.
Network gradients use autograd; no full-trajectory differentiation is performed. Every inference consumes a complete
explicit history, so candidate branches cannot contaminate hidden states.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import random
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from . import SCHEMA
from .datasets import PositionDataset, CaseBatchSampler, dataset_fingerprint, validate_episode
from .features import FEATURE_NAMES, FEATURE_UNITS, fit_scaler, transform
from .io import fingerprint, read_json, sha256, write_json, load_episode
from .contracts import ensure_output_path
from .models import SignedSPolicy, architecture
from .position_loss import PositionOracle


TARGET = "absolute_signed_S"
CHECKPOINT_VERSION = 2


def source_fingerprints():
    here = Path(__file__).parent
    return {name: sha256(here / name) for name in ("models.py", "ml.py", "datasets.py", "features.py", "position_loss.py", "native.py")}


def environment_report():
    packages = {}
    for name in ("torch", "numpy", "mamba-ssm", "causal-conv1d", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(os=platform.platform(), python=platform.python_version(), packages=packages,
                cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                cuda_devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])


def _seed(config):
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config.get("threads", 1)))
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _device(config, *, official=False):
    requested = config.get("device", "auto")
    requested = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch/runtime has no usable CUDA GPU")
    if official and device.type != "cuda":
        raise RuntimeError("official Mamba-2 requires CUDA; select reference explicitly for CPU equation checks")
    return device


def _criterion(config):
    if config.get("loss") != "position_huber":
        raise ValueError("S imitation loss is not supported by this experiment")
    return None, "Huber_of_3D_position_distance_m"


def _optimizer(model, config):
    # Upstream Mamba marks A_log, D and dt_bias to exclude decay.
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if getattr(parameter, "_no_weight_decay", False) or name.endswith("bias")
         else decay).append(parameter)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": float(config.get("weight_decay", 1e-4))},
        {"params": no_decay, "weight_decay": 0.}], lr=float(config.get("learning_rate", 1e-3)))


def _atomic_torch_save(path, checkpoint):
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rng_state():
    np_state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": [np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng_state(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    saved = state["numpy"]
    np.random.set_state((saved[0], np.asarray(saved[1], dtype=np.uint32), saved[2], saved[3], saved[4]))
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("saved CUDA RNG devices differ from the resume environment")
        torch.cuda.set_rng_state_all(state["cuda"])


def restore_training_state(model, optimizer, generator, saved):
    """Restore the current last state, never substitute selected best weights."""
    model.load_state_dict(saved["state_dict"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    generator.set_state(saved["sampler_rng_state"])
    _restore_rng_state(saved["rng_state"])


def _training_config(config):
    # Whether restoration is allowed is operational, not a scientific change.
    scientific = deepcopy({key: value for key, value in config.items() if key != "resume_training"})
    # Stat-based cache hints are operational; content identity stays scientific.
    scientific.pop("verified_resource_hashes", None)
    if isinstance(scientific.get("native"), dict):
        scientific["native"].pop("verified_resource_hashes", None)
    return scientific


def _validate_resume_checkpoint(checkpoint, expected):
    if not isinstance(checkpoint, dict):
        raise ValueError("resume checkpoint is not a dictionary")
    for key, value in expected.items():
        if fingerprint(checkpoint.get(key)) != fingerprint(value):
            raise ValueError(f"resume checkpoint {key} differs; preserve this run and use a new output")
    required = ("optimizer_state_dict", "rng_state", "sampler_rng_state", "history", "epoch", "state_dict")
    if any(key not in checkpoint for key in required):
        raise ValueError("resume checkpoint lacks optimizer/RNG/history state")
    if len(checkpoint["history"]) != checkpoint["epoch"]:
        raise ValueError("resume checkpoint epoch/history mismatch")
    if any(not torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
        raise ValueError("resume checkpoint contains nonfinite model weights")


def _model_architecture(kind, config, points):
    if kind != "mamba2":
        raise ValueError("this no-search experiment is Mamba-2 only")
    return dict(kind=kind, history_points=points, feature_count=len(FEATURE_NAMES),
                mamba2=architecture(config))


def _make_policy(spec):
    if spec.get("kind") != "mamba2":
        raise ValueError("only Mamba-2 checkpoints belong to this experiment")
    return SignedSPolicy(spec["mamba2"], spec["feature_count"])


def policy_batch_loss(model, batch, dataset, oracle, device, *, training):
    """One batch: current policy S -> current-state physical position loss.

    Validation explicitly disables autograd and never owns an optimizer.
    Kept separate for limited artificial-network unit verification.
    """
    model.train(training)
    inputs, indices = batch
    with torch.set_grad_enabled(training):
        prediction = model(inputs.to(device))
        contexts = [dataset.context(int(index)) for index in indices]
        loss = oracle.loss(prediction, contexts, training=training)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite local position loss")
        return loss


def save_epoch_checkpoints(best_path, last_path, state, best_saved, *, improved):
    """Commit latest optimizer/RNG/current weights separately from selected best.

    A non-best epoch does not load or replace the model's current weights.
    The embedded best snapshot repairs interrupted best/last atomic commits.
    """
    if improved:
        best_saved = deepcopy(state)
        _atomic_torch_save(best_path, best_saved)
    if best_saved is None:
        raise ValueError("a first finite validation best is required")
    last = {**state, "best_checkpoint": best_saved}
    _atomic_torch_save(last_path, last)
    return best_saved


def _checkpoint_base(architecture_spec, scaler, data_id, config, task):
    return dict(checkpoint_version=CHECKPOINT_VERSION, schema=SCHEMA, task=task,
                architecture=architecture_spec, feature_names=FEATURE_NAMES,
                feature_units=FEATURE_UNITS, input_frame="common reference RTN of GCRF/TCG state",
                scaler_filename="scaler.json", scaler_fingerprint=scaler["fingerprint"],
                history_points=scaler["history_points"], dataset_fingerprint=data_id,
                training_config_fingerprint=fingerprint(_training_config(config)),
                source_sha256=source_fingerprints(), environment=environment_report(),
                stateless_history=True, stateful_inference=False)


def _fit(model, train_set, val_set, config, destination, checkpoint_base, *, oracle, initial_checkpoint=None):
    destination = ensure_output_path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    best_path, last_path = destination / "best.pt", destination / "last.pt"
    summary_path = destination / "training_summary.json"
    allow_resume = config.get("resume_training", True)
    if not isinstance(allow_resume, bool):
        raise ValueError("resume_training must be boolean")
    existing = best_path.exists() or last_path.exists() or summary_path.exists()
    if existing and not allow_resume:
        raise FileExistsError(f"preserve prior checkpoints; use a new generation/output directory: {destination}")
    saved, best_saved = None, None
    if existing:
        restore_path = last_path if last_path.exists() else best_path
        if not restore_path.exists():
            raise ValueError("training summary exists without a restorable checkpoint")
        saved = torch.load(restore_path, map_location="cpu", weights_only=True)
        _validate_resume_checkpoint(saved, checkpoint_base)
        best_saved = saved.get("best_checkpoint", saved)
        _validate_resume_checkpoint(best_saved, checkpoint_base)
        if best_path.exists():
            disk_best = torch.load(best_path, map_location="cpu", weights_only=True)
            _validate_resume_checkpoint(disk_best, checkpoint_base)
        if summary_path.exists():
            summary = read_json(summary_path)
            if (not saved.get("training_complete") or not last_path.exists() or not best_path.exists()
                    or summary.get("checkpoint_sha256") != sha256(best_path)
                    or summary.get("last_checkpoint_sha256") != sha256(last_path)
                    or summary.get("epochs_run") != saved["epoch"]
                    or summary.get("best_epoch") != saved.get("best_epoch")):
                raise ValueError("completed training summary/checkpoint generation mismatch")
            return {**summary, "reused_completed": True, "resume_verified": True}
    official = checkpoint_base["architecture"].get("mamba2", {}).get("backend") == "official"
    device = _device(config, official=official)
    if saved is None and initial_checkpoint is not None:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        for key in ("schema", "architecture", "feature_names", "scaler_fingerprint", "source_sha256"):
            if initial.get(key) != checkpoint_base.get(key):
                raise ValueError("previous-generation model incompatible: " + key)
        model.load_state_dict(initial["state_dict"], strict=True)
    model.to(device)
    criterion, loss_name = _criterion(config)
    optimizer = _optimizer(model, config)
    seed = int(config.get("seed", 42))
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(config.get("batch_size", 64))
    if batch_size < 1 or int(config.get("epochs", 100)) < 1 or int(config.get("patience", 10)) < 1:
        raise ValueError("batch_size, epochs and patience must be positive")
    train_loader = DataLoader(train_set, batch_sampler=CaseBatchSampler(train_set,batch_size,generator))
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    history, best, best_epoch, stale = [], math.inf, None, 0
    first_epoch, resumed_from, prior_elapsed = 1, None, 0.
    if saved is not None:
        restore_training_state(model, optimizer, generator, saved)
        history = deepcopy(saved["history"])
        best = float(saved.get("best_validation_loss", best_saved["validation_loss"]))
        best_epoch = int(saved.get("best_epoch", best_saved["epoch"]))
        stale = int(saved.get("stale_epochs", 0))
        first_epoch = int(saved["epoch"]) + 1
        resumed_from = int(saved["epoch"])
        prior_elapsed = float(saved.get("elapsed_training_sec", 0.))
        if (best_saved["epoch"] != best_epoch or len(history) != saved["epoch"]
                or not math.isfinite(best) or best_saved["validation_loss"] != best or stale < 0):
            raise ValueError("resume best/epoch/early-stop state mismatch")
        if not summary_path.exists():
            # Only an interrupted, strictly validated same-run generation may
            # repair an absent or newer uncommitted best file from last.pt.
            if not best_path.exists() or disk_best["epoch"] != best_epoch:
                _atomic_torch_save(best_path, best_saved)
            elif (disk_best["validation_loss"] != best_saved["validation_loss"] or
                  set(disk_best["state_dict"]) != set(best_saved["state_dict"]) or
                  any(not torch.equal(disk_best["state_dict"][key], value)
                      for key, value in best_saved["state_dict"].items())):
                raise ValueError("same-epoch best model weights differ from the committed resume snapshot")
            if not last_path.exists():
                _atomic_torch_save(last_path, {**saved, "best_checkpoint": best_saved})
    start = time.perf_counter()

    def batch_loss(batch, dataset):
        return policy_batch_loss(model, batch, dataset, oracle, device, training=model.training)

    complete_at_restore = saved is not None and bool(saved.get("training_complete"))
    epoch_range = () if complete_at_restore else range(first_epoch, int(config.get("epochs", 100)) + 1)
    for epoch in epoch_range:
        model.train()
        train_loss = 0.
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(batch, train_set)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite neural training loss")
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(batch[0])
        model.eval()
        val_loss = 0.
        with torch.no_grad():
            for batch in val_loader:
                value = float(batch_loss(batch, val_set))
                if not math.isfinite(value):
                    raise FloatingPointError("nonfinite neural validation loss")
                val_loss += value * len(batch[0])
        train_loss /= len(train_set)
        val_loss /= len(val_set)
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss))
        improved = val_loss < best - float(config.get("min_delta", 1e-8))
        if improved:
            best, best_epoch, stale = val_loss, epoch, 0
        else:
            stale += 1
        complete = epoch == int(config.get("epochs", 100)) or stale >= int(config.get("patience", 10))
        state = {**deepcopy(checkpoint_base), "epoch": epoch, "state_dict": {
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                 "optimizer_state_dict": optimizer.state_dict(), "rng_state": _rng_state(),
                 "sampler_rng_state": generator.get_state(), "history": history.copy(),
                 "loss": loss_name, "train_loss": train_loss, "validation_loss": val_loss,
                 "selected_by": "validation_loss_only", "best_epoch": best_epoch,
                 "best_validation_loss": best, "stale_epochs": stale,
                 "training_complete": complete,
                 "elapsed_training_sec": prior_elapsed + time.perf_counter() - start}
        best_saved = save_epoch_checkpoints(best_path, last_path, state, best_saved, improved=improved)
        write_json(destination / "history.json", history)
        if stale >= int(config.get("patience", 10)):
            break
    summary = dict(checkpoint_path=str((destination / "best.pt").resolve()),
                   last_checkpoint_path=str((destination / "last.pt").resolve()),
                   epochs_run=len(history), best_epoch=best_epoch, best_validation_loss=best,
                   elapsed_training_sec=prior_elapsed + time.perf_counter() - start, device=str(device),
                   loss=loss_name, optimizer="AdamW", train_samples=len(train_set),
                   validation_samples=len(val_set), test_used_for_selection=False,
                   scope="local one-second position loss; central FD at output S; network autograd",
                   stateless_history=True, resume_training="strict same-run optimizer/RNG/sampler/early-stop restoration",
                   resumed_from_epoch=resumed_from, reused_completed=False, resume_verified=saved is not None,
                   training_complete=True, checkpoint_sha256=sha256(best_path),
                   last_checkpoint_sha256=sha256(last_path))
    write_json(destination / "training_summary.json", summary)
    return summary


def _initial_train_episodes(catalog, points):
    """Streaming source: only initial train observations fit normalization."""
    for ref in catalog.iter_refs(split="train", maximum_generation=0):
        if ref["generation"] != 0:
            raise ValueError("normalization must use generation-zero train only")
        if sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("initial training episode changed since registration")
        episode = validate_episode(load_episode(ref["path"]), points)
        for key in ("case_id", "split", "generation", "native_identity"):
            if episode[key] != ref[key]:
                raise ValueError("scaler episode/catalog mismatch: " + key)
        yield episode


def _scaler(catalog, config, destination):
    points = int(config["history_points"])
    scaler = fit_scaler(_initial_train_episodes(catalog, points), points,
                        float(config.get("rho_ref", 1e-12)))
    path = ensure_output_path(Path(destination) / "scaler.json")
    if path.exists() and read_json(path) != scaler:
        raise ValueError("destination scaler belongs to different initial train data")
    if not path.exists():
        write_json(path, scaler)
    return scaler, path


def train_policies(catalog, config, out_dir, previous=None, maximum_generation=0):
    """Explicit later job. No collection, teacher search or eager case drawing."""
    from .config import require_training_choices
    require_training_choices(config)
    points = int(config["history_points"])
    kinds = config.get("model", {}).get("kinds", ["mamba2"])
    if list(kinds) != ["mamba2"]:
        raise ValueError("model.kinds must be exactly ['mamba2']; MLP is not run")
    if maximum_generation < 0 or (previous is None and maximum_generation != 0):
        raise ValueError("later generations must inherit the previous best and frozen scaler")
    out_dir = ensure_output_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if previous is None:
        scaler, scaler_path = _scaler(catalog, config, out_dir)
    else:
        scaler = read_json(previous["scaler_path"])
        transform(np.zeros((1, len(FEATURE_NAMES))), scaler)
        if scaler.get("generation") != 0:
            raise ValueError("later generations must retain the initial train scaler")
        scaler_path = out_dir / "scaler.json"
        if scaler_path.exists() and read_json(scaler_path) != scaler:
            raise ValueError("previous-generation scaler mismatch")
        write_json(scaler_path, scaler)
    train = PositionDataset(catalog, scaler, "train", points, maximum_generation)
    validation = PositionDataset(catalog, scaler, "validation", points, 0)
    data_id = dataset_fingerprint(catalog, points, maximum_generation)
    result = {"schema": SCHEMA, "target": TARGET, "scaler_path": str(scaler_path.resolve()),
              "dataset_fingerprint": data_id, "maximum_generation": maximum_generation,
              "models": {}}
    kind = "mamba2"
    _seed(config["model"])
    spec = _model_architecture(kind, config["model"], points)
    scientific_config = {**config["model"], "position_loss": config["position_loss"],
                         "space_weather": config["space_weather"], "native": config["native"]}
    base = _checkpoint_base(spec, scaler, data_id, scientific_config, "policy")
    base["position_loss"] = config["position_loss"]
    base["initial_checkpoint_sha256"] = sha256(previous[kind]) if previous else None
    base.update(output_semantics=TARGET, output_activation="linear",
                maximum_generation=maximum_generation,
                episode_source_counts=dict(train=len(train.refs), validation=len(validation.refs)),
                dataset_storage="SQLite catalog plus bounded lazy case cache",
                scaler_policy="initial generation-zero train only; frozen across generations")
    oracle = PositionOracle(config, out_dir / kind / "position_oracle")
    try:
        summary = _fit(_make_policy(spec), train, validation, config["model"], out_dir / kind,
                       base, oracle=oracle, initial_checkpoint=previous[kind] if previous else None)
    finally:
        oracle.close()
    result["models"][kind] = summary
    result[kind] = summary["checkpoint_path"]
    write_json(out_dir / "policies.json", result)
    return result


def _load_checkpoint(path, scaler_path, task, device=None):
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("schema") != SCHEMA or checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION or
            checkpoint.get("task") != task or checkpoint.get("feature_names") != FEATURE_NAMES or
            checkpoint.get("feature_units") != FEATURE_UNITS or not checkpoint.get("stateless_history")):
        raise ValueError("checkpoint/schema/feature contract mismatch")
    if (checkpoint.get("architecture", {}).get("history_points") != checkpoint.get("history_points") or
            checkpoint.get("architecture", {}).get("feature_count") != len(FEATURE_NAMES)):
        raise ValueError("checkpoint architecture/history/feature dimensions mismatch")
    if checkpoint.get("source_sha256") != source_fingerprints():
        raise ValueError("checkpoint neural/feature source fingerprint differs from current code")
    scaler_path = Path(scaler_path) if scaler_path is not None else path.parent.parent / "scaler.json"
    scaler = read_json(scaler_path)
    if (scaler.get("fingerprint") != checkpoint.get("scaler_fingerprint") or
            scaler.get("history_points") != checkpoint.get("history_points")):
        raise ValueError("checkpoint/scaler/history fingerprint mismatch")
    transform(np.zeros((1, len(FEATURE_NAMES))), scaler)  # Validate complete scaler fingerprint.
    return checkpoint, scaler


class PolicyPredictor:
    def __init__(self, checkpoint, scaler_path=None, *, device=None):
        checkpoint_path = Path(checkpoint)
        checkpoint, self.scaler = _load_checkpoint(checkpoint, scaler_path, "policy")
        if checkpoint.get("output_semantics") != TARGET or checkpoint.get("output_activation") != "linear":
            raise ValueError("checkpoint does not predict signed absolute S")
        self.metadata = checkpoint
        self.fingerprint = sha256(checkpoint_path)
        self.points = checkpoint["history_points"]
        official = checkpoint["architecture"].get("mamba2", {}).get("backend") == "official"
        self.device = _device({"device": device or ("cuda" if official else "cpu")}, official=official)
        self.model = _make_policy(checkpoint["architecture"]).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        if any(not torch.isfinite(value).all() for value in self.model.state_dict().values()):
            raise ValueError("checkpoint contains nonfinite weights")
        self.model.eval()

    def predict(self, raw_history):
        values = np.asarray(raw_history, dtype=np.float64)
        if values.shape != (self.points, len(FEATURE_NAMES)):
            raise ValueError("policy requires one complete [history_points,19] history")
        values = transform(values, self.scaler).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("history cannot be represented as finite float32")
        with torch.no_grad():
            result = float(self.model(torch.from_numpy(values[None]).to(self.device)).item())
        if not math.isfinite(result):
            raise FloatingPointError("policy predicted nonfinite absolute S")
        return result

    __call__ = predict


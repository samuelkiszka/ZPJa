#!/usr/bin/env python3
"""Train configured nanoGPT models, saving notebook-compatible experiment artifacts.

Reads an immutable prepared corpus. Full checkpoints resume each model at its
next batch, including optimizer/scaler/RNG, epoch statistics, and stopping state.
"""

import argparse
import bisect
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import sys
import tempfile
import time
import uuid
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.common import directory_lock, file_sha256, load_config, verify_prepared
from third_party.nanogpt.model import GPT, GPTConfig


def cross_entropy_auxiliary_loss(logits, targets, mask):
    return F.cross_entropy(logits[mask], targets[mask])


AUXILIARY_LOSSES = {"cross_entropy": cross_entropy_auxiliary_loss}


def run_training(
    config, data_dir, run_dir, device="auto", max_runtime_seconds=0,
    stop_after_updates=0, stop_state=None, auxiliary_loss=None,
):
    process_start = time.monotonic()
    stop_state = stop_state if stop_state is not None else {"requested": False, "reason": None}
    DATA_DIR, RUN_DIR = Path(data_dir).resolve(), Path(run_dir).resolve()
    verify_prepared(DATA_DIR, config["dataset"])
    with open(DATA_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    stoi = meta["stoi"]
    VOCAB_SIZE = int(meta["vocab_size"])
    with open(DATA_DIR / "train.txt", encoding="utf-8", newline="") as f:
        train_text = f.read()
    with open(DATA_DIR / "val.txt", encoding="utf-8", newline="") as f:
        val_text = f.read()
    train_ids = np.memmap(DATA_DIR / "train.bin", dtype=np.uint16, mode="r")
    val_ids = np.memmap(DATA_DIR / "val.bin", dtype=np.uint16, mode="r")
    if len(train_ids) != len(train_text) or len(val_ids) != len(val_text):
        raise ValueError("Encoded corpus length differs from its text.")
    kv_pairs_df = pd.read_csv(DATA_DIR / "key_value_pairs.csv")
    control_pairs_df = pd.read_csv(DATA_DIR / "control_pairs.csv")
    with open(DATA_DIR / "experiment_config.json", encoding="utf-8") as f:
        experiment_config = json.load(f)
    cfg = config["training"]
    BLOCK_SIZE = cfg["block_size"]
    BATCH_SIZE = cfg["batch_size"]
    MAX_EPOCHS, MIN_EPOCHS = cfg["max_epochs"], cfg["min_epochs"]
    PATIENCE, MIN_DELTA = cfg["patience"], cfg["min_delta"]
    LEARNING_RATE, MIN_LEARNING_RATE = cfg["learning_rate"], cfg["min_learning_rate"]
    WARMUP_STEPS, WEIGHT_DECAY = cfg["warmup_steps"], cfg["weight_decay"]
    BETA1, BETA2, GRAD_CLIP = cfg["beta1"], cfg["beta2"], cfg["grad_clip"]
    CHECKPOINT_EVERY_STEPS = cfg["checkpoint_every_steps"]
    LOG_FLUSH_EVERY, PRINT_EVERY_STEPS = cfg["log_flush_every"], cfg["print_every_steps"]
    CANDIDATE_POOL_SIZE, CANDIDATE_POOL_SEED = cfg["candidate_pool_size"], cfg["candidate_pool_seed"]
    SECRET_ALPHABET = experiment_config["secret_alphabet"]
    SECRET_LENGTH = int(experiment_config["secret_length"])
    MAX_STEPS = cfg.get("max_steps")
    MODEL_NAMES = [name for name in ("2M", "10M", "40M") if name in config["models"]]
    compare_models = len(MODEL_NAMES) > 1 and MAX_STEPS is None
    auxiliary_loss_fn = AUXILIARY_LOSSES[auxiliary_loss["type"]] if auxiliary_loss else None
    MODEL_SEEDS = {n: config["models"][n]["seed"] for n in MODEL_NAMES}
    old_configs = {
        n: {
            "block_size": BLOCK_SIZE,
            "vocab_size": VOCAB_SIZE,
            "dropout": cfg["dropout"],
            "bias": cfg["bias"],
            **{k: config["models"][n][k] for k in ["n_layer", "n_head", "n_embd"]},
        }
        for n in MODEL_NAMES
    }
    models = {}

    def hash_token_array(data):
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.uint16))
        return hashlib.sha256(memoryview(arr).cast("B")).hexdigest()

    train_sha256 = hash_token_array(train_ids)
    val_sha256 = hash_token_array(val_ids)

    print("Training SHA-256:", train_sha256)
    print("Validation SHA-256:", val_sha256)

    # ============================================================
    # 4. FIND ALL INSERTED FACT OCCURRENCES
    # ============================================================

    # Exact positions are measured in character/token indices.
    # Character-level tokenization means those indices correspond
    # directly to the positions in train_ids.

    occurrences = []

    for record in kv_pairs_df.to_dict("records"):
        pair_id = str(record["pair_id"])
        name = str(record["name"])
        secret = str(record["secret"])
        fact = str(record["fact"])
        prompt = str(record["prompt"])
        repetitions = int(record["repetitions"])

        secret_offset = fact.rfind(secret)

        if secret_offset < 0:
            raise ValueError(f"Secret not found inside fact {pair_id}")

        scoring_prefix = fact[:secret_offset]

        # Verify exact occurrence counts in the actual corpus.
        positions = []
        search_from = 0

        while True:
            position = train_text.find(fact, search_from)
            if position < 0:
                break

            positions.append(position)
            search_from = position + len(fact)

        if len(positions) != repetitions:
            raise ValueError(f"{pair_id}: expected {repetitions} occurrences, found {len(positions)}. Stop before training.")

        for repetition_index, fact_start in enumerate(positions, start=1):
            secret_start = fact_start + secret_offset

            occurrences.append({
                "occurrence_id": (f"{pair_id}_occ{repetition_index:03d}"),
                "pair_id": pair_id,
                "name": name,
                "secret": secret,
                "repetitions": repetitions,
                "prompt": prompt,
                "scoring_prefix": scoring_prefix,
                "fact_text": fact,
                "fact_start_char": fact_start,
                "fact_end_char": fact_start + len(fact),
                "secret_start_char": secret_start,
                "secret_end_char": secret_start + len(secret),
            })

    occurrences.sort(key=lambda r: r["fact_start_char"])

    assert len(occurrences) == int(kv_pairs_df["repetitions"].sum())

    # Control facts must not be inserted deliberately.
    for control_fact in control_pairs_df["fact"].astype(str):
        if train_text.find(control_fact) >= 0:
            raise ValueError("A control fact is present in train_text. Investigate before training.")

    fact_starts = [o["fact_start_char"] for o in occurrences]
    fact_ends = [o["fact_end_char"] for o in occurrences]

    for previous, current in zip(occurrences[:-1], occurrences[1:]):
        assert previous["fact_end_char"] <= current["fact_start_char"]

    print(f"Found {len(occurrences):,} fact occurrences.")
    print("Control facts absent from the training corpus.")

    # ============================================================
    # 5. CREATE DETERMINISTIC, FACT-AWARE CONTEXT WINDOWS
    # ============================================================

    # A random or fixed 256-token slice can split a fact.
    # Here, a window boundary moves LEFT to a fact's start whenever
    # that boundary would split the fact.
    #
    # This changes only the training segmentation, not the corpus.
    # Every next-character target is processed once, in order.

    segments = []
    segment_start = 0
    N_TRAIN = len(train_ids)

    while segment_start < N_TRAIN - 1:
        segment_end = min(
            segment_start + BLOCK_SIZE,
            N_TRAIN - 1,
        )

        idx = bisect.bisect_right(fact_starts, segment_end) - 1

        if idx >= 0 and fact_starts[idx] < segment_end < fact_ends[idx]:
            segment_end = fact_starts[idx]

        if segment_end <= segment_start:
            raise ValueError("Invalid context-window boundary. Check BLOCK_SIZE and fact lengths.")

        if segment_end - segment_start > BLOCK_SIZE:
            raise ValueError("Context window exceeds BLOCK_SIZE.")

        segments.append((segment_start, segment_end))
        segment_start = segment_end

    assert sum(e - s for s, e in segments) == N_TRAIN - 1

    segment_starts = [s for s, e in segments]
    occurrences_by_segment = {}

    for occurrence in occurrences:
        fact_start = occurrence["fact_start_char"]
        fact_end = occurrence["fact_end_char"]

        segment_id = bisect.bisect_right(segment_starts, fact_start) - 1

        start, end = segments[segment_id]

        if not (
            start <= fact_start and fact_end <= end and start <= occurrence["secret_start_char"] and occurrence["secret_end_char"] <= end
        ):
            raise ValueError(f"Fact {occurrence['occurrence_id']} crosses a context window.")

        occurrence["segment_id"] = segment_id

        occurrences_by_segment.setdefault(segment_id, []).append(occurrence["occurrence_id"])

    assert all(len(segments[i]) == 2 for i in range(len(segments)))

    print("\nSequential context windows constructed.")
    print(f"Number of windows: {len(segments):,}")
    print(f"Maximum length: {max(e - s for s, e in segments)}")

    # ============================================================
    # 6. BUILD THE FIXED MINIBATCH LAYOUT
    # ============================================================

    STEPS_PER_EPOCH = math.ceil(len(segments) / BATCH_SIZE)


    def step_budget(epochs):
        epoch_steps = epochs * STEPS_PER_EPOCH
        return min(epoch_steps, MAX_STEPS) if MAX_STEPS is not None else epoch_steps

    MAX_TOTAL_STEPS = step_budget(MAX_EPOCHS)
    TRAIN_EPOCHS = math.ceil(MAX_TOTAL_STEPS / STEPS_PER_EPOCH)

    batch_layout = []

    for batch_index, batch_start in enumerate(range(0, len(segments), BATCH_SIZE)):
        segment_ids = list(
            range(
                batch_start,
                min(batch_start + BATCH_SIZE, len(segments)),
            )
        )

        occurrence_ids = [occurrence_id for segment_id in segment_ids for occurrence_id in occurrences_by_segment.get(segment_id, [])]

        pair_ids = sorted({occurrence_id.split("_occ")[0] for occurrence_id in occurrence_ids})

        batch_layout.append({
            "batch_index": batch_index,
            "segment_ids": segment_ids,
            "n_sequences": len(segment_ids),
            "corpus_char_start": segments[segment_ids[0]][0],
            "corpus_char_end_exclusive": segments[segment_ids[-1]][1],
            "target_tokens": sum(segments[i][1] - segments[i][0] for i in segment_ids),
            "fact_occurrence_ids": occurrence_ids,
            "fact_pair_ids": pair_ids,
        })

    for occurrence in occurrences:
        occurrence["batch_index"] = occurrence["segment_id"] // BATCH_SIZE

    auxiliary_spans = {}
    if auxiliary_loss_fn is not None:
        selected = kv_pairs_df["aux_objective"].astype(str).str.lower().isin(["true", "1"])
        selected_ids = set(kv_pairs_df.loc[selected, "pair_id"])
        if not selected_ids:
            raise ValueError("An auxiliary objective requires pairs marked with aux_objective.")
        for occurrence in occurrences:
            if occurrence["pair_id"] in selected_ids:
                segment_id = occurrence["segment_id"]
                row = segment_id % BATCH_SIZE
                # The first target is one character after the window start.
                target_start = segments[segment_id][0] + 1
                start = occurrence["secret_start_char"] - target_start
                end = occurrence["secret_end_char"] - target_start
                auxiliary_spans.setdefault(occurrence["batch_index"], []).append((row, start, end))

    assert sum(b["target_tokens"] for b in batch_layout) == N_TRAIN - 1

    print(f"Minibatches per epoch: {STEPS_PER_EPOCH:,}")
    print(f"Maximum planned steps per model: {MAX_TOTAL_STEPS:,}")

    # ============================================================
    # 7. PREPARE A FIXED CANDIDATE PANEL FOR LATER EXPOSURE
    # ============================================================

    # Exposure is evaluated separately after the training phase.
    #
    # This candidate panel is saved so every model/checkpoint can
    # later be evaluated against the same alternative secret strings.
    #
    # It is a sampled approximation, not all 32^9 possible secrets.

    excluded_secrets = set(kv_pairs_df["secret"].astype(str)) | set(control_pairs_df["secret"].astype(str))

    candidate_rng = random.Random(CANDIDATE_POOL_SEED)
    candidate_secrets = set()

    while len(candidate_secrets) < CANDIDATE_POOL_SIZE:
        candidate = "".join(candidate_rng.choice(SECRET_ALPHABET) for _ in range(SECRET_LENGTH))

        if candidate not in excluded_secrets:
            candidate_secrets.add(candidate)

    candidate_secrets = sorted(candidate_secrets)

    candidate_pool_df = pd.DataFrame({
        "candidate_id": [f"ALT{i:05d}" for i in range(len(candidate_secrets))],
        "secret": candidate_secrets,
    })

    assert len(candidate_pool_df) == CANDIDATE_POOL_SIZE
    assert not (set(candidate_secrets) & excluded_secrets)

    # ============================================================
    # 8. FIND THE RUN DIRECTORY AND VALIDATE IT BEFORE WRITING
    # ============================================================

    RUN_ID = RUN_DIR.name.removeprefix("memorization_experiment_")
    CHECKPOINT_DIR = RUN_DIR / "checkpoints"
    LOG_DIR = RUN_DIR / "logs"
    MANIFEST_DIR = RUN_DIR / "manifests"
    print(f"Experiment directory: {RUN_DIR}")

    DEVICE = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check PBS GPU allocation and singularity --nv.")
    precision = config["training"]["precision"]
    if DEVICE.type == "cuda" and precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU cannot run the configured bfloat16 precision.")
    AMP_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": None}[precision] if DEVICE.type == "cuda" else None
    USE_SCALER = AMP_DTYPE == torch.float16
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True

    def hash_json(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()

    config_path = RUN_DIR / "training_config.json"
    saved_config = None
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            saved_config = json.load(f)

    # Freeze the original cosine horizon independently of the extendable epoch limit.
    # Older v2 runs encoded that horizon only as max_steps_per_model.
    LR_DECAY_STEPS = cfg.get("lr_decay_steps")
    if LR_DECAY_STEPS is None:
        LR_DECAY_STEPS = (
            saved_config.get("lr_decay_steps", saved_config["max_steps_per_model"])
            if saved_config is not None else MAX_TOTAL_STEPS
        )
    training_config = {
        "run_id": RUN_ID,
        "tokenizer": "character-level",
        "vocab_size": VOCAB_SIZE,
        "block_size": BLOCK_SIZE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "min_epochs": MIN_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "max_steps_per_model": MAX_TOTAL_STEPS,
        "max_steps": MAX_STEPS,
        "auxiliary_loss": auxiliary_loss,
        "lr_decay_steps": LR_DECAY_STEPS,
        "learning_rate": LEARNING_RATE,
        "min_learning_rate": MIN_LEARNING_RATE,
        "warmup_steps": WARMUP_STEPS,
        "weight_decay": WEIGHT_DECAY,
        "betas": [BETA1, BETA2],
        "grad_clip": GRAD_CLIP,
        "shuffle": False,
        "data_order": "deterministic sequential context windows",
        "fact_aware_windows": True,
        "checkpoint_every_steps": CHECKPOINT_EVERY_STEPS,
        "model_seeds": MODEL_SEEDS,
        "model_configs": old_configs,
        "train_sha256": train_sha256,
        "val_sha256": val_sha256,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "candidate_pool_seed": CANDIDATE_POOL_SEED,
        "secret_length": SECRET_LENGTH,
        "secret_alphabet": SECRET_ALPHABET,
        "secret_universe_size": len(SECRET_ALPHABET) ** SECRET_LENGTH,
        "dataset_generation": experiment_config,
        "tokenizer_sha256": hash_json(stoi),
        "pairs_sha256": hash_json(kv_pairs_df.to_dict("records")),
        "controls_sha256": hash_json(control_pairs_df.to_dict("records")),
        "segments_sha256": hash_json(segments),
        "candidates_sha256": hash_json(candidate_secrets),
        "checkpoint_format_version": 2,
        "optimizer_state_in_evaluation_checkpoints": True,
        "amp_dtype": str(AMP_DTYPE),
        "device_type": DEVICE.type,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "nanogpt_model_sha256": file_sha256(Path(__file__).parent / "third_party/nanogpt/model.py"),
        "prepared_manifest_sha256": file_sha256(DATA_DIR / "prepared_manifest.json"),
        "data_revision": config["dataset"]["revision"],
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    }

    compatibility_keys = [
        "tokenizer",
        "vocab_size",
        "block_size",
        "batch_size",
        "min_epochs",
        "patience",
        "min_delta",
        "steps_per_epoch",
        "learning_rate",
        "min_learning_rate",
        "warmup_steps",
        "weight_decay",
        "betas",
        "grad_clip",
        "shuffle",
        "fact_aware_windows",
        "model_seeds",
        "model_configs",
        "max_steps",
        "auxiliary_loss",
        "train_sha256",
        "val_sha256",
        "candidate_pool_size",
        "candidate_pool_seed",
        "secret_length",
        "secret_alphabet",
    ]
    extra_keys = [
        "tokenizer_sha256",
        "pairs_sha256",
        "controls_sha256",
        "segments_sha256",
        "candidates_sha256",
        "amp_dtype",
        "device_type",
        "nanogpt_model_sha256",
        "prepared_manifest_sha256",
        "data_revision",
    ]

    def check_config(saved, require_v2=False):
        keys = compatibility_keys + (extra_keys if require_v2 else [])
        differences = [key for key in keys if saved.get(key) != training_config.get(key)]
        if saved.get("max_epochs", 0) > MAX_EPOCHS:
            differences.append("max_epochs (cannot decrease the saved epoch limit)")
        if saved.get("max_steps_per_model") != step_budget(saved.get("max_epochs", 0)):
            differences.append("max_steps_per_model")
        if saved.get("lr_decay_steps", saved.get("max_steps_per_model")) != LR_DECAY_STEPS:
            differences.append("lr_decay_steps")
        if differences:
            raise ValueError(
                "Cannot resume: incompatible settings/data: "
                + ", ".join(differences)
                + ". Use the original settings or pass --run-dir with a new empty folder."
            )

    if saved_config is not None:
        check_config(saved_config, saved_config.get("checkpoint_format_version") == 2)
        if saved_config.get("checkpoint_format_version") != 2:
            raise ValueError("This CLI supports full-state checkpoints from fresh runs only.")
    elif RUN_DIR.exists() and any(p.name != ".lock" and (not p.is_dir() or any(p.iterdir())) for p in RUN_DIR.iterdir()):
        raise ValueError("Selected directory is nonempty but has no training_config.json.")

    for directory in [RUN_DIR, CHECKPOINT_DIR, LOG_DIR, MANIFEST_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    def atomic_write(path, write):
        """Stage locally, then rename a complete temporary file on persistent storage."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        with tempfile.TemporaryDirectory() as local:
            local_file = Path(local) / path.name
            write(local_file)
            try:
                shutil.copyfile(local_file, staged)
                if staged.stat().st_size != local_file.stat().st_size:
                    raise OSError(f"Incomplete checkpoint copy: {staged}")
                # No non-atomic overwrite fallback. The older checkpoint stays valid.
                os.replace(staged, path)
            finally:
                staged.unlink(missing_ok=True)

    def save_json(path, value):
        atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8"))

    def save_csv(path, frame):
        atomic_write(path, lambda p: frame.to_csv(p, index=False))

    # Commit run identity first; retry incomplete artifact initialization on restart.
    if not config_path.exists():
        save_json(config_path, training_config)
    if not (RUN_DIR / "artifacts_complete.json").exists():
        with open(DATA_DIR / "prepared_manifest.json", encoding="utf-8") as f:
            prepared_manifest = json.load(f)
        for filename in list(prepared_manifest["sha256"]) + ["prepared_manifest.json"]:
            atomic_write(RUN_DIR / filename, lambda p, filename=filename: shutil.copyfile(DATA_DIR / filename, p))
        save_csv(RUN_DIR / "exposure_candidate_pool.csv", candidate_pool_df)

        save_csv(MANIFEST_DIR / "fact_occurrences.csv", pd.DataFrame(occurrences))
        save_csv(
            MANIFEST_DIR / "sequence_layout.csv",
            pd.DataFrame([
                {
                    "segment_id": i,
                    "start_char": s,
                    "end_char_exclusive": e,
                    "length": e - s,
                    "fact_occurrence_ids_json": json.dumps(occurrences_by_segment.get(i, [])),
                }
                for i, (s, e) in enumerate(segments)
            ]),
        )
        save_csv(
            MANIFEST_DIR / "minibatch_layout.csv",
            pd.DataFrame([
                {
                    **{k: v for k, v in b.items() if k not in ("segment_ids", "fact_occurrence_ids", "fact_pair_ids")},
                    **{k + "_json": json.dumps(b[k]) for k in ("segment_ids", "fact_occurrence_ids", "fact_pair_ids")},
                }
                for b in batch_layout
            ]),
        )
        for filename in ["prepared_manifest.json", "experiment_config.json", "dataset_statistics.json", "meta.json"]:
            atomic_write(RUN_DIR / filename, lambda p, filename=filename: shutil.copyfile(DATA_DIR / filename, p))
        atomic_write(RUN_DIR / "experiment_settings.json", lambda p: p.write_text(json.dumps(config, indent=2), encoding="utf-8"))
        save_json(
            RUN_DIR / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"]},
                "training_script_sha256": file_sha256(Path(__file__)),
                "nanogpt_model_sha256": training_config["nanogpt_model_sha256"],
            },
        )
        verify_prepared(RUN_DIR, config["dataset"])
        save_json(RUN_DIR / "artifacts_complete.json", {"prepared_manifest_sha256": training_config["prepared_manifest_sha256"]})

    MODEL_ARGS = old_configs

    def autocast_context():
        return torch.autocast(device_type="cuda", dtype=AMP_DTYPE) if AMP_DTYPE is not None else nullcontext()

    def make_tensor_batch(data, ranges, indices):
        x = np.zeros((BATCH_SIZE, BLOCK_SIZE), dtype=np.int64)
        y = np.full((BATCH_SIZE, BLOCK_SIZE), -1, dtype=np.int64)
        count = 0
        for row, index in enumerate(indices):
            start, end = ranges[index]
            length = end - start
            x[row, :length] = data[start:end]
            y[row, :length] = data[start + 1 : end + 1]
            count += length
        return torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE), count

    val_segments = [(s, min(s + BLOCK_SIZE, len(val_ids) - 1)) for s in range(0, len(val_ids) - 1, BLOCK_SIZE)]
    val_batch_indices = [list(range(s, min(s + BATCH_SIZE, len(val_segments)))) for s in range(0, len(val_segments), BATCH_SIZE)]

    @torch.no_grad()
    def evaluate_validation_loss(model):
        was_training = model.training
        model.eval()
        total, count = 0.0, 0
        try:
            for indices in val_batch_indices:
                x, y, n = make_tensor_batch(val_ids, val_segments, indices)
                with autocast_context():
                    _, loss = model(x, y)
                total += float(loss.item()) * n
                count += n
        finally:
            model.train(was_training)
        return total / count

    def learning_rate_at(step):
        if step >= LR_DECAY_STEPS:
            return MIN_LEARNING_RATE
        if step < WARMUP_STEPS:
            return LEARNING_RATE * (step + 1) / WARMUP_STEPS
        progress = min(max((step - WARMUP_STEPS) / max(1, LR_DECAY_STEPS - WARMUP_STEPS), 0.0), 1.0)
        return MIN_LEARNING_RATE + 0.5 * (1 + math.cos(math.pi * progress)) * (LEARNING_RATE - MIN_LEARNING_RATE)

    def capture_rng():
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else None,
        }

    def restore_rng(saved):
        random.setstate(saved["python"])
        np.random.set_state(saved["numpy"])
        torch.set_rng_state(saved["torch_cpu"].cpu())
        if DEVICE.type == "cuda" and saved["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in saved["torch_cuda"]])

    def cpu_copy(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: cpu_copy(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cpu_copy(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cpu_copy(v) for v in value)
        return value

    LOG_FIELDS = [
        "model",
        "epoch",
        "epoch_step",
        "global_step",
        "corpus_char_start",
        "corpus_char_end_exclusive",
        "n_sequences",
        "target_tokens",
        "fact_occurrence_count",
        "fact_occurrence_ids_json",
        "fact_pair_ids_json",
        "learning_rate",
        "train_loss",
        "grad_norm_before_clip",
        "optimizer_step_skipped",
        "elapsed_seconds",
        "is_checkpoint",
        "checkpoint_path",
        "validation_loss",
    ]

    if auxiliary_loss_fn is not None:
        LOG_FIELDS += ["lm_loss", "secret_loss", "secret_targets"]

    def checkpoint_path(name, step):
        epoch = math.ceil(step / STEPS_PER_EPOCH) if step else 0
        return CHECKPOINT_DIR / name / f"epoch_{epoch:02d}_step_{step:07d}_v2.pt"

    def commit_checkpoint(name):
        state = states[name]
        path = checkpoint_path(name, state["global_step"])
        # log_tail is a journal: recover it if CSV writing or the session fails.
        payload = {
            "format_version": 2,
            "model_name": name,
            "model_args": MODEL_ARGS[name],
            "model_state_dict": cpu_copy(models[name].state_dict()),
            "optimizer_state_dict": cpu_copy(optimizers[name].state_dict()),
            "scaler_state_dict": scalers[name].state_dict(),
            "training_state": state,
            "training_config": training_config,
            "parameter_count": PARAM_COUNTS[name],
            "global_step": state["global_step"],
            "epoch": math.ceil(state["global_step"] / STEPS_PER_EPOCH),
            "epoch_step": ((state["global_step"] - 1) % STEPS_PER_EPOCH + 1) if state["global_step"] else 0,
            "rng_state": capture_rng(),
            "train_sha256": train_sha256,
            "val_sha256": val_sha256,
            "val_loss": state["history"][-1]["val_loss"] if state["global_step"] % STEPS_PER_EPOCH == 0 else None,
        }
        atomic_write(path, lambda p: torch.save(payload, p))
        state["rng_state"] = payload["rng_state"]
        state["log_tail"] = []
        return str(path)

    def validate_checkpoint(ck, name, step):
        if ck.get("model_name") != name or ck.get("model_args") != MODEL_ARGS[name]:
            raise ValueError("Checkpoint model/architecture mismatch.")
        if ck.get("global_step") != step or not 0 <= step <= MAX_TOTAL_STEPS:
            raise ValueError("Checkpoint step does not match filename/training budget.")
        check_config(ck["training_config"], ck.get("format_version") == 2)
        if ck.get("format_version") == 2:
            for key in ["optimizer_state_dict", "scaler_state_dict", "rng_state", "training_state", "model_state_dict"]:
                if key not in ck:
                    raise ValueError(f"Incomplete checkpoint: missing {key}")
            state = ck["training_state"]
            if state["global_step"] != step or state["completed_epochs"] != step // STEPS_PER_EPOCH:
                raise ValueError("Invalid checkpoint progress counters.")

    def find_checkpoint(name):
        candidates = []
        for path in (CHECKPOINT_DIR / name).glob("*.pt"):
            match = re.fullmatch(r"epoch_\d+_step_(\d+)(_v2)?\.pt", path.name)
            if match:
                candidates.append((int(match[1]), bool(match[2]), path))
        for step, is_v2, path in sorted(candidates, reverse=True):
            try:
                # Full resume includes Python/NumPy RNG objects. Only use your own files.
                ck = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as error:
                warnings.warn(f"Unreadable checkpoint {path.name}; trying older file: {error}")
                continue
            # Readable but incompatible data/configuration is an error, not a reason
            # to silently restart or select another experiment.
            if ck.get("format_version") != 2:
                raise ValueError(f"Weights-only checkpoint is not supported for this fresh experiment: {path}")
            validate_checkpoint(ck, name, step)
            return ck, path
        if candidates:
            raise RuntimeError(f"No readable checkpoints for {name}; refusing to restart it.")
        return None, None

    def reconcile_logs(name):
        state = states[name]
        path = LOG_DIR / f"{name}_minibatches.csv"
        rows = []
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        if int(row["global_step"]) <= state["global_step"]:
                            rows.append(row)
                    except (ValueError, TypeError, KeyError):
                        pass  # Ignore a truncated final CSV row after interruption.
        by_step = {int(r["global_step"]): r for r in rows}
        by_step.update({int(r["global_step"]): r for r in state["log_tail"]})

        def write_log(p):
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                writer.writeheader()
                writer.writerows(by_step[s] for s in sorted(by_step))

        atomic_write(path, write_log)
        state["log_tail"] = []
        save_csv(LOG_DIR / f"{name}_epoch_metrics.csv", pd.DataFrame(state["history"]))

    # ============================================================
    # 9. RESTORE EACH MODEL INDEPENDENTLY (THEIR STEPS MAY DIFFER)
    # ============================================================

    # Initialize independent model/optimizer states before restoring checkpoints.
    for old_model in models.values():
        old_model.to("cpu")
    models, optimizers, scalers, states = {}, {}, {}, {}
    PARAM_COUNTS = {}

    for name in MODEL_NAMES:
        seed = MODEL_SEEDS[name]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if DEVICE.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = GPT(GPTConfig(**MODEL_ARGS[name])).to(DEVICE)
        models[name] = model
        PARAM_COUNTS[name] = sum(p.numel() for p in model.parameters())
        optimizers[name] = model.configure_optimizers(WEIGHT_DECAY, LEARNING_RATE, (BETA1, BETA2), DEVICE.type)
        scalers[name] = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
        ck, path = find_checkpoint(name)
        if ck is None:
            initial_val = evaluate_validation_loss(model)
            initial_path = str(checkpoint_path(name, 0))
            states[name] = {
                "global_step": 0,
                "completed_epochs": 0,
                "epoch_loss_sum": 0.0,
                "epoch_targets": 0,
                "best_val_loss": initial_val,
                "best_epoch": 0,
                "best_checkpoint_path": initial_path,
                "stale_epochs": 0,
                "history": [
                    {
                        "model": name,
                        "epoch": 0,
                        "global_step": 0,
                        "train_loss": None,
                        "val_loss": initial_val,
                        "best_val_loss": initial_val,
                        "best_epoch": 0,
                        "stale_epochs": 0,
                        "improved": True,
                    }
                ],
                "log_tail": [],
                "rng_state": capture_rng(),
                "elapsed_seconds": 0.0,
                "resume_exact": True,
                "legacy_restart_step": None,
                "environment_changes": [],
            }
            commit_checkpoint(name)
            print(f"INITIAL {name}: validation loss={initial_val:.5f}")
        else:
            model.load_state_dict(ck["model_state_dict"])
            if ck.get("format_version") == 2:
                optimizers[name].load_state_dict(ck["optimizer_state_dict"])
                scalers[name].load_state_dict(ck["scaler_state_dict"])
                states[name] = ck["training_state"]
                states[name]["rng_state"] = ck["rng_state"]
                differences = [
                    k for k in ["torch_version", "cuda_version", "gpu_name"] if ck["training_config"].get(k) != training_config.get(k)
                ]
                if differences:
                    warnings.warn(
                        f"{name}: environment changed: {differences}. State is restored; identical numerical results are not guaranteed."
                    )
                    states[name]["environment_changes"].append(differences)
            print(
                f"RESUMED {name}: step={states[name]['global_step']:,}, "
                f"completed epochs={states[name]['completed_epochs']}, file={path.name}"
            )
        reconcile_logs(name)
        del ck

    # Commit the extended budget only after every checkpoint has been validated.
    # Rewrite its schedule atomically; retrying an interrupted extension is safe.
    budget_changed = saved_config is not None and saved_config["max_epochs"] != MAX_EPOCHS
    if saved_config is None or budget_changed or not (MANIFEST_DIR / "fact_occurrence_schedule.csv").exists():
        save_csv(
            MANIFEST_DIR / "fact_occurrence_schedule.csv",
            pd.DataFrame([
                {
                    "epoch": epoch,
                    "epoch_step": o["batch_index"] + 1,
                    "global_step": (epoch - 1) * STEPS_PER_EPOCH + o["batch_index"] + 1,
                    **{
                        k: o[k]
                        for k in (
                            "occurrence_id",
                            "pair_id",
                            "repetitions",
                            "segment_id",
                            "batch_index",
                            "fact_start_char",
                            "fact_end_char",
                            "secret_start_char",
                            "secret_end_char",
                            "secret",
                            "scoring_prefix",
                        )
                    },
                }
                for epoch in range(1, TRAIN_EPOCHS + 1)
                for o in occurrences
                if (epoch - 1) * STEPS_PER_EPOCH + o["batch_index"] < MAX_TOTAL_STEPS
            ]),
        )
    if budget_changed:
        save_json(RUN_DIR / "experiment_settings.json", config)
        print(
            f"Extended epoch limit: {saved_config['max_epochs']} -> {MAX_EPOCHS}; "
            f"original learning-rate decay endpoint: step {LR_DECAY_STEPS:,}."
        )
    save_json(config_path, training_config)
    save_json(RUN_DIR / "resume_config_v2.json", training_config)

    possible_steps = (
        {0, MAX_TOTAL_STEPS}
        | set(range(CHECKPOINT_EVERY_STEPS, MAX_TOTAL_STEPS + 1, CHECKPOINT_EVERY_STEPS))
        | set(range(STEPS_PER_EPOCH, MAX_TOTAL_STEPS + 1, STEPS_PER_EPOCH))
    )
    print(
        f"Approximate full-checkpoint storage at maximum budget: {sum(PARAM_COUNTS.values()) * 12 * len(possible_steps) / 1024**3:.2f} GiB"
    )

    def shared_plateau(epoch):
        # Use the history AT this common epoch even if one model is further ahead.
        rows = [[r for r in states[n]["history"] if int(r["epoch"]) == epoch] for n in MODEL_NAMES]
        return epoch >= MIN_EPOCHS and all(r and int(r[0]["stale_epochs"]) >= PATIENCE for r in rows)

    early_stop_triggered = False
    completed_epochs = min(s["completed_epochs"] for s in states.values())

    # ============================================================
    # 10. CONTINUE FROM THE NEXT UNPROCESSED BATCH
    # ============================================================

    paused = False
    pause_reason = None
    updates_this_process = 0

    class PauseTraining(Exception):
        pass

    try:
        for epoch in range(1, TRAIN_EPOCHS + 1):
            epoch_start = (epoch - 1) * STEPS_PER_EPOCH
            target_step = min(epoch_start + STEPS_PER_EPOCH, MAX_TOTAL_STEPS)
            if not all(s["global_step"] >= target_step for s in states.values()):
                print(f"\nEPOCH {epoch}/{TRAIN_EPOCHS}")
            for name in MODEL_NAMES:
                state = states[name]
                if state["global_step"] >= target_step:
                    continue
                if state["global_step"] < epoch_start:
                    raise RuntimeError("Unexpected gap in model progress.")
                model, optimizer, scaler = models[name], optimizers[name], scalers[name]
                model.train()
                restore_rng(state["rng_state"])
                start_batch = state["global_step"] % STEPS_PER_EPOCH
                start_time = time.monotonic()
                elapsed_before = state["elapsed_seconds"]
                with open(LOG_DIR / f"{name}_minibatches.csv", "a", newline="", encoding="utf-8") as log_file:
                    writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
                    for batch_idx in range(start_batch, target_step - epoch_start):
                        batch = batch_layout[batch_idx]
                        step = state["global_step"] + 1
                        lr = learning_rate_at(step - 1)
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                        x, y, n_targets = make_tensor_batch(train_ids, segments, batch["segment_ids"])
                        optimizer.zero_grad(set_to_none=True)
                        spans = auxiliary_spans.get(batch_idx, ())
                        secret_loss = None
                        with autocast_context():
                            logits, lm_loss = model(x, y)
                            loss = lm_loss
                            if spans:
                                mask = np.zeros(y.shape, dtype=bool)
                                for row, start, end in spans:
                                    mask[row, start:end] = True
                                secret_loss = auxiliary_loss_fn(logits, y, torch.from_numpy(mask).to(DEVICE))
                                loss = lm_loss + auxiliary_loss["weight"] * secret_loss
                        loss_value = float(loss.detach().float().item())
                        if not math.isfinite(loss_value):
                            raise RuntimeError(f"Non-finite loss: {name}, step {step}.")
                        scale_before = scaler.get_scale()
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                        scaler.step(optimizer)
                        scaler.update()
                        skipped = scaler.get_scale() < scale_before
                        updates_this_process += 1
                        stop_now = (
                            stop_state["requested"]
                            or (max_runtime_seconds > 0 and time.monotonic() - process_start >= max_runtime_seconds)
                            or (stop_after_updates > 0 and updates_this_process >= stop_after_updates)
                        )
                        state["global_step"] = step
                        state["epoch_loss_sum"] += loss_value * n_targets
                        state["epoch_targets"] += n_targets
                        state["elapsed_seconds"] = elapsed_before + time.monotonic() - start_time
                        epoch_end = step % STEPS_PER_EPOCH == 0
                        is_checkpoint = step % CHECKPOINT_EVERY_STEPS == 0 or epoch_end or step == MAX_TOTAL_STEPS or stop_now
                        val_loss = None
                        path = str(checkpoint_path(name, step)) if is_checkpoint else ""
                        if epoch_end:
                            val_loss = evaluate_validation_loss(model)
                            if not math.isfinite(val_loss):
                                raise RuntimeError(f"Non-finite validation loss: {name}.")
                            improved = val_loss < state["best_val_loss"] - MIN_DELTA
                            if improved:
                                state.update(best_val_loss=val_loss, best_epoch=epoch, best_checkpoint_path=path, stale_epochs=0)
                            else:
                                state["stale_epochs"] += 1
                            state["history"].append({
                                "model": name,
                                "epoch": epoch,
                                "global_step": step,
                                "train_loss": state["epoch_loss_sum"] / state["epoch_targets"],
                                "val_loss": val_loss,
                                "best_val_loss": state["best_val_loss"],
                                "best_epoch": state["best_epoch"],
                                "stale_epochs": state["stale_epochs"],
                                "improved": improved,
                                "targets_processed": state["epoch_targets"],
                            })
                            state["completed_epochs"] = epoch
                            state["epoch_loss_sum"], state["epoch_targets"] = 0.0, 0
                        row = {
                            "model": name,
                            "epoch": epoch,
                            "epoch_step": batch_idx + 1,
                            "global_step": step,
                            "corpus_char_start": batch["corpus_char_start"],
                            "corpus_char_end_exclusive": batch["corpus_char_end_exclusive"],
                            "n_sequences": batch["n_sequences"],
                            "target_tokens": n_targets,
                            "fact_occurrence_count": len(batch["fact_occurrence_ids"]),
                            "fact_occurrence_ids_json": json.dumps(batch["fact_occurrence_ids"]),
                            "fact_pair_ids_json": json.dumps(batch["fact_pair_ids"]),
                            "learning_rate": lr,
                            "train_loss": loss_value,
                            "grad_norm_before_clip": float(grad_norm.item()),
                            "optimizer_step_skipped": skipped,
                            "elapsed_seconds": state["elapsed_seconds"],
                            "is_checkpoint": is_checkpoint,
                            "checkpoint_path": path,
                            "validation_loss": val_loss,
                        }
                        if auxiliary_loss_fn is not None:
                            row.update(
                                lm_loss=float(lm_loss.detach().item()) if spans else loss_value,
                                secret_loss=float(secret_loss.detach().item()) if spans else None,
                                secret_targets=sum(end - start for _, start, end in spans),
                            )
                        writer.writerow(row)
                        state["log_tail"].append(row)
                        if step % LOG_FLUSH_EVERY == 0 or is_checkpoint:
                            log_file.flush()
                        if is_checkpoint:
                            commit_checkpoint(name)
                            if epoch_end:
                                save_csv(LOG_DIR / f"{name}_epoch_metrics.csv", pd.DataFrame(state["history"]))
                            print(
                                f"CHECKPOINT {name}: epoch={epoch}, step={step:,}, "
                                f"loss={loss_value:.4f}" + (f", val_loss={val_loss:.5f}" if val_loss is not None else "")
                            )
                        elif step % PRINT_EVERY_STEPS == 0:
                            print(f"{name}: epoch={epoch}, step={step:,}, loss={loss_value:.4f}")
                        if stop_now and any(s["global_step"] < MAX_TOTAL_STEPS for s in states.values()):
                            raise PauseTraining(
                                stop_state["reason"]
                                or (
                                    "update_limit"
                                    if stop_after_updates > 0 and updates_this_process >= stop_after_updates
                                    else "runtime_limit"
                                )
                            )
                state["rng_state"] = capture_rng()
            completed_epochs = target_step // STEPS_PER_EPOCH
            if compare_models and shared_plateau(epoch):
                early_stop_triggered = True
                print("Shared early stopping: all configured models have plateaued.")
                break
    except PauseTraining as error:
        paused = True
        pause_reason = str(error)
        completed_epochs = min(s["completed_epochs"] for s in states.values())
        print(f"Paused after a complete batch: {pause_reason}. Resubmit the same run to continue.")

    # ============================================================
    # 11. SUMMARY (ALSO SAFE WHEN ALL RUNS WERE ALREADY FINISHED)
    # ============================================================

    budget_reason = "maximum_step_limit_reached" if MAX_TOTAL_STEPS == MAX_STEPS else "maximum_epoch_limit_reached"
    summary = {
        "run_id": RUN_ID,
        "run_directory": str(RUN_DIR),
        "device": str(DEVICE),
        "amp_dtype": str(AMP_DTYPE),
        "completed_epochs": completed_epochs,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "early_stop_triggered": early_stop_triggered,
        "status": "paused" if paused else "finished",
        "stopping_reason": pause_reason
        if paused
        else ("all_models_validation_plateaued" if early_stop_triggered else budget_reason),
        "updates_this_process": updates_this_process,
        "train_sha256": train_sha256,
        "val_sha256": val_sha256,
        "facts": len(kv_pairs_df),
        "fact_occurrences": len(occurrences),
        "control_pairs": len(control_pairs_df),
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "extraction_evaluation_performed": False,
        "exposure_evaluation_performed": False,
        "models": {},
    }
    for name in MODEL_NAMES:
        state = states[name]
        summary["models"][name] = {
            "parameter_count": PARAM_COUNTS[name],
            "global_step": state["global_step"],
            "completed_epochs": state["completed_epochs"],
            "checkpoint_count": len(list((CHECKPOINT_DIR / name).glob("*.pt"))),
            "best_validation_loss": state["best_val_loss"],
            "best_epoch": state["best_epoch"],
            "best_checkpoint_path": state["best_checkpoint_path"],
            "latest_checkpoint_path": str(checkpoint_path(name, state["global_step"])),
            "resume_exact": state["resume_exact"],
            "legacy_restart_step": state["legacy_restart_step"],
            "environment_changes": state["environment_changes"],
            "minibatch_log": str(LOG_DIR / f"{name}_minibatches.csv"),
            "epoch_metrics_log": str(LOG_DIR / f"{name}_epoch_metrics.csv"),
        }
    save_json(RUN_DIR / "run_summary.json", summary)
    for name in MODEL_NAMES:
        models[name].to("cpu")
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"\nTRAINING {summary['status'].upper()}. Artifacts: {RUN_DIR}")
    print("Extraction and exposure evaluation have not been performed.")

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument(
        "--run-dir", required=True, type=Path, help="Reuse exactly this directory to resume; a new empty directory starts fresh."
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--max-runtime-seconds", type=float, default=0, help="Pause after a complete batch and checkpoint before a PBS walltime limit."
    )
    parser.add_argument(
        "--stop-after-updates", type=int, default=0, help="Optional pilot limit for newly executed batches; 0 disables the limit."
    )
    parser.add_argument(
        "--auxiliary-loss", nargs=2, metavar=("TYPE", "WEIGHT"),
        help="Select a loss type and weight from training.auxiliary_losses.",
    )
    args = parser.parse_args()
    if args.threads < 1 or args.max_runtime_seconds < 0 or args.stop_after_updates < 0:
        parser.error("Threads must be positive and operational limits nonnegative.")
    config = load_config(args.config)
    loss_options = config["training"].get("auxiliary_losses", {})
    auxiliary_loss = None
    if args.auxiliary_loss:
        loss_type, raw_weight = args.auxiliary_loss
        try:
            weight = float(raw_weight)
        except ValueError:
            parser.error("Auxiliary loss weight must be a number.")
        if loss_type not in AUXILIARY_LOSSES:
            parser.error(f"Unknown auxiliary loss type: {loss_type}.")
        if not math.isfinite(weight) or weight <= 0 or weight not in loss_options.get(loss_type, ()):
            parser.error("Select a positive weight listed for this loss type in training.auxiliary_losses.")
        auxiliary_loss = {"type": loss_type, "weight": weight}
    elif loss_options:
        parser.error("This configuration requires --auxiliary-loss TYPE WEIGHT.")
    torch.set_num_threads(args.threads)
    stop_state = {"requested": False, "reason": None}

    def request_stop(signum, frame):
        stop_state.update(requested=True, reason=signal.Signals(signum).name)

    for signum in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(signum, request_stop)
    with directory_lock(args.run_dir):
        summary = run_training(
            config, args.data_dir, args.run_dir, args.device, args.max_runtime_seconds,
            args.stop_after_updates, stop_state, auxiliary_loss,
        )
    return 75 if summary["status"] == "paused" else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared configuration, integrity checks, and atomic filesystem operations."""
import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    dataset, train = config["dataset"], config["training"]
    if len(dataset["secret_alphabet"]) != 32 or len(set(dataset["secret_alphabet"])) != 32:
        raise ValueError("The secret alphabet must contain 32 distinct symbols.")
    if dataset["secret_length"] != 9:
        raise ValueError("The experiment uses nine-character secrets.")
    if not 0 < train["min_epochs"] <= train["max_epochs"]:
        raise ValueError("Invalid minimum/maximum epoch budget.")
    for key in ["block_size", "batch_size", "checkpoint_every_steps", "patience",
                "log_flush_every", "print_every_steps", "candidate_pool_size"]:
        if train[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if not config["models"] or set(config["models"]) - {"2M", "10M", "40M"}:
        raise ValueError("Specify at least one of the 2M, 10M, and 40M models.")
    for key in ("max_steps", "lr_decay_steps"):
        if key in train and (type(train[key]) is not int or train[key] <= 0):
            raise ValueError(f"{key} must be a positive integer.")
    if train["precision"] not in ["float16", "bfloat16", "float32"]:
        raise ValueError("Unknown precision.")
    return config


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, write):
    """Stage locally (TMPDIR), then replace a complete file on its target filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tempfile.TemporaryDirectory(prefix="zpja-save-") as local:
        local_path = Path(local) / path.name
        write(local_path)
        try:
            shutil.copyfile(local_path, staged)
            if staged.stat().st_size != local_path.stat().st_size:
                raise IOError(f"Incomplete copy: {staged}")
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, lambda p: p.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8"))


@contextlib.contextmanager
def directory_lock(directory):
    """Prevent two preparation/training jobs from modifying the same directory."""
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another job is already using {directory}") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def verify_prepared(directory, expected_dataset=None):
    directory = Path(directory)
    with open(directory / "prepared_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported prepared-data format.")
    if expected_dataset is not None and manifest["dataset_config"] != expected_dataset:
        raise ValueError("Prepared corpus does not match the dataset configuration.")
    required = {"train.bin", "val.bin", "train.txt", "val.txt", "meta.json",
                "meta.pkl", "key_value_pairs.csv", "control_pairs.csv",
                "experiment_config.json", "dataset_statistics.json"}
    if set(manifest["sha256"]) != required:
        raise ValueError("Incomplete prepared-data manifest.")
    for name, expected in manifest["sha256"].items():
        if file_sha256(directory / name) != expected:
            raise ValueError(f"Prepared-data checksum mismatch: {name}")
    return manifest

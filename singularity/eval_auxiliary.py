#!/usr/bin/env python3
"""Evaluate extraction and exposure for one auxiliary run."""

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import torch

import eval_acc
from src.common import directory_lock, save_json


def log(message):
    print(message, flush=True)


def load_exposure_evaluator():
    if importlib.util.find_spec("scipy") is None:
        target = Path(tempfile.gettempdir()) / "zpja-eval-deps"
        sys.path.insert(0, str(target))
        if importlib.util.find_spec("scipy") is None:
            log("Installing scipy==1.15.3 into job scratch for exposure evaluation.")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                 "--no-deps", "--only-binary=:all:", "--no-cache-dir", "--target", str(target),
                 "scipy==1.15.3"],
                check=True,
            )
            importlib.invalidate_caches()
    return importlib.import_module("eval_exposure")


def result_config(template, run, output, stem, checkpoints, device, threads):
    return {
        **template,
        "run_dir": str(run),
        "checkpoint_globs": checkpoints,
        "output_csv": str(output / f"{stem}.csv"),
        "summary_csv": str(output / f"{stem}_summary.csv"),
        "device": device,
        "num_threads": threads,
    }


def exposure_complete(config, pair_count):
    summary = Path(config["summary_csv"])
    if not summary.is_file() or not Path(config["output_csv"]).is_file():
        return False
    with summary.open(newline="", encoding="utf-8") as stream:
        completed = {
            row["checkpoint"] for row in csv.DictReader(stream)
            if row["scope"] == "overall" and row["pairs"] == str(pair_count)
        }
    return set(config["checkpoint_globs"]) == completed


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--accuracy-config", type=Path, default=PROJECT_DIR / "configs/eval_acc.json")
    parser.add_argument("--exposure-config", type=Path, default=PROJECT_DIR / "configs/eval_exposure.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-runtime-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.threads < 1 or args.max_runtime_seconds < 0:
        parser.error("Threads must be positive and the runtime budget nonnegative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the evaluation container.")

    run = args.run_dir.resolve()
    pattern = str(run / "checkpoints" / "*" / "*.pt")
    checkpoints = [str(path) for path in eval_acc.discover_checkpoints({"checkpoint_globs": [pattern]})]
    log(f"{run.name}: {len(checkpoints)} checkpoints for extraction and exposure.")
    output = run / "evaluation"
    accuracy = result_config(
        eval_acc.load_config(args.accuracy_config),
        run, output, "extraction_accuracy", checkpoints, args.device, args.threads,
    )
    accuracy["overwrite"] = True
    exposure = result_config(
        json.loads(args.exposure_config.read_text(encoding="utf-8")),
        run, output, "exposure", checkpoints, args.device, args.threads,
    )
    exposure.update(checkpoint_glob_all=pattern, model_filter=None, resume=True)
    exposure.pop("checkpoint_steps", None)
    training = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
    pair_count = len(eval_acc.read_pairs(run, exposure, training))

    with directory_lock(output):
        accuracy_config = output / "eval_acc_config.json"
        accuracy_done = (
            accuracy_config.is_file()
            and json.loads(accuracy_config.read_text(encoding="utf-8")) == accuracy
            and all(Path(accuracy[field]).is_file() for field in ("output_csv", "summary_csv"))
        )
        exposure_done = exposure_complete(exposure, pair_count)
        if not exposure_done:
            exposure_evaluator = load_exposure_evaluator()
            exposure_evaluator.DEVICE = torch.device(args.device)
        if accuracy_done:
            log("Extraction already complete for this configuration.")
        else:
            accuracy_config.unlink(missing_ok=True)
            eval_acc.evaluate(accuracy)
            save_json(accuracy_config, accuracy)
        if exposure_done:
            log("Exposure already complete for these checkpoints.")
            return 0

        if args.max_runtime_seconds:
            exposure["max_runtime_seconds"] = max(0, args.max_runtime_seconds - (time.monotonic() - start))
            if not exposure["max_runtime_seconds"]:
                log("Runtime budget reached after extraction. Resubmit to run exposure.")
                return 75
        save_json(output / "eval_exposure_config.json", exposure)
        exposure_evaluator.evaluate(exposure, log)
        if not exposure_complete(exposure, pair_count):
            log("Exposure evaluation is incomplete. Resubmit to resume it.")
            return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

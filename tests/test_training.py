"""Small real nanoGPT runs covering corpus determinism and restart behavior."""
import contextlib
import copy
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare_data
import train
from src.common import directory_lock, load_config, verify_prepared

torch.set_num_threads(1)


def small_config():
    config = load_config(ROOT / "configs/baseline.json")
    config["dataset"].update(target_train_chars=1800, target_val_chars=240,
        repetition_buckets=[1, 2, 4], pairs_per_bucket=2, aux_pairs_per_bucket=1)
    for spec in config["models"].values():
        spec.update(n_layer=1, n_head=2, n_embd=8)
    config["training"].update(block_size=96, batch_size=4, max_epochs=2,
        min_epochs=1, patience=3, dropout=0.15, checkpoint_every_steps=2,
        candidate_pool_size=16, warmup_steps=2)
    return config


def nested_equal(case, left, right):
    if torch.is_tensor(left):
        case.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        case.assertEqual(set(left), set(right))
        for key in left:
            nested_equal(case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            nested_equal(case, a, b)
    else:
        case.assertEqual(left, right)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="zpja-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.config = small_config()
        self.data = self.base / "prepared"
        self.datasets = ([{"text": "Once upon a time.\r\nA child laughed and played."}
                          for _ in range(100)],
                         [{"text": "A little dog played with the child."} for _ in range(20)])
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_data.prepare(self.config, self.data, datasets=self.datasets)

    def run_train(self, directory, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return train.run_training(self.config, self.data, directory, device="cpu", **kwargs)

    def checkpoint(self, summary, name):
        return torch.load(summary["models"][name]["latest_checkpoint_path"],
                          map_location="cpu", weights_only=False)

    def compare(self, a, b):
        for name in ["2M", "10M", "40M"]:
            ca, cb = self.checkpoint(a, name), self.checkpoint(b, name)
            for key in ["model_state_dict", "optimizer_state_dict", "scaler_state_dict"]:
                nested_equal(self, ca[key], cb[key])
            nested_equal(self, ca["training_state"]["history"], cb["training_state"]["history"])
            self.assertTrue(cb["optimizer_state_dict"]["state"])
            self.assertEqual(cb["training_state"]["epoch_targets"], 0)
            with open(b["models"][name]["minibatch_log"], newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["global_step"]) for r in rows],
                             list(range(1, cb["global_step"] + 1)))

    def test_preparation_is_reproducible_and_checked(self):
        original = verify_prepared(self.data, self.config["dataset"])
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_data.prepare(self.config, self.data, datasets=self.datasets)
        self.assertEqual(original, verify_prepared(self.data))
        second = self.base / "second"
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_data.prepare(self.config, second, datasets=self.datasets)
        self.assertEqual(original, verify_prepared(second))
        with open(self.data / "train.bin", "r+b") as f:
            f.write(b"\xff\xff")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify_prepared(self.data)

    def test_mid_epoch_resume_matches_uninterrupted_with_scaler(self):
        real_scaler = torch.amp.GradScaler
        # Exercise nonempty mixed-precision scaler state on a CPU test machine.
        with mock.patch.object(torch.amp, "GradScaler", side_effect=lambda *a, **k:
                               real_scaler("cpu", enabled=True, init_scale=32,
                                           growth_interval=3)):
            reference = self.run_train(self.base / "reference")
            interrupted_dir = self.base / "resumed"
            cut = reference["steps_per_epoch"] + 2
            paused = self.run_train(interrupted_dir, stop_after_updates=cut)
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(paused["models"]["2M"]["completed_epochs"], 1)
            self.assertEqual(paused["models"]["10M"]["global_step"], 2)
            self.assertEqual(paused["models"]["40M"]["global_step"], 0)
            # Recover the latest journal even if its corresponding CSV rows vanished.
            log = Path(paused["models"]["10M"]["minibatch_log"])
            log.write_text(log.read_text().splitlines()[0] + "\n")
            # Ignore a partially copied file and fall back from a corrupt .pt file.
            folder = interrupted_dir / "checkpoints/10M"
            (folder / "epoch_01_step_0000003_v2.pt.tmp").write_bytes(b"partial")
            (folder / "epoch_01_step_0000004_v2.pt").write_bytes(b"corrupt")
            resumed = self.run_train(interrupted_dir)
            self.compare(reference, resumed)
            before = {p: p.stat().st_mtime_ns for p in interrupted_dir.glob("checkpoints/*/*.pt")}
            rerun = self.run_train(interrupted_dir)
            self.compare(reference, rerun)
            self.assertEqual(before, {p: p.stat().st_mtime_ns
                                     for p in interrupted_dir.glob("checkpoints/*/*.pt")})

    def test_epoch_boundary_and_shared_early_stopping(self):
        reference = self.run_train(self.base / "reference")
        run = self.base / "boundary"
        paused = self.run_train(run, stop_after_updates=reference["steps_per_epoch"])
        self.assertEqual(paused["models"]["2M"]["completed_epochs"], 1)
        self.compare(reference, self.run_train(run))
        self.config["training"].update(min_delta=100, patience=1)
        stopped = self.run_train(self.base / "plateau")
        self.assertTrue(stopped["early_stop_triggered"])
        self.assertEqual(stopped["completed_epochs"], 1)
        rerun = self.run_train(self.base / "plateau")
        self.assertEqual(rerun["completed_epochs"], 1)
        self.assertEqual(rerun["updates_this_process"], 0)

    def test_incompatible_settings_and_concurrent_writers_are_rejected(self):
        run = self.base / "run"
        self.run_train(run, stop_after_updates=1)
        self.config["training"]["batch_size"] += 1
        with self.assertRaisesRegex(ValueError, "incompatible settings"):
            self.run_train(run)
        with directory_lock(run):
            with self.assertRaisesRegex(RuntimeError, "already using"):
                with directory_lock(run):
                    pass

    def test_signal_request_creates_a_resumable_checkpoint(self):
        result = self.run_train(self.base / "signal", stop_state={
            "requested": True, "reason": "SIGTERM"})
        self.assertEqual(result["status"], "paused")
        self.assertEqual(result["stopping_reason"], "SIGTERM")
        self.assertEqual(result["models"]["2M"]["global_step"], 1)
        self.assertIn("rng_state", self.checkpoint(result, "2M"))

    def test_interrupted_initial_artifact_copy_can_be_retried(self):
        run = self.base / "initialization"
        replace = os.replace
        def fail_first_data_copy(source, target):
            if Path(target).name == "train.bin":
                raise OSError("simulated storage interruption")
            return replace(source, target)
        with mock.patch.object(os, "replace", side_effect=fail_first_data_copy):
            with self.assertRaisesRegex(OSError, "simulated storage"):
                self.run_train(run)
        self.assertTrue((run / "training_config.json").exists())
        self.assertFalse((run / "artifacts_complete.json").exists())
        retried = self.run_train(run, stop_after_updates=1)
        self.assertEqual(retried["status"], "paused")
        self.assertTrue((run / "artifacts_complete.json").exists())
        verify_prepared(run, self.config["dataset"])


class SubmissionTests(unittest.TestCase):
    def test_dependency_chain_and_failure_status(self):
        with tempfile.TemporaryDirectory(prefix="zpja-qsub-") as t:
            path = Path(t)
            qsub = path / "qsub"
            qsub.write_text("#!/usr/bin/env python3\n"
                "import json, os, pathlib, sys\n"
                "p=pathlib.Path(os.environ['QSUB_CAPTURE'])\n"
                "rows=p.read_text().splitlines() if p.exists() else []\n"
                "with p.open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                "print(str(100+len(rows))+'.pbs.example')\n")
            qsub.chmod(0o755)
            capture = path / "calls.jsonl"
            env = {**os.environ, "PATH": f"{path}:{os.environ['PATH']}",
                   "QSUB_CAPTURE": str(capture), "DATA_ROOT": str(path / "data"),
                   "CONTAINER_IMAGE": str(path / "test.sif"), "RUN_NAME": "test"}
            subprocess.run(["bash", str(ROOT / "singularity/submit.sh"), "all"],
                           env=env, check=True, capture_output=True, text=True)
            rows = [json.loads(line) for line in capture.read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0][-1], "singularity/job_build.sh")
            self.assertIn("depend=afterok:100.pbs.example", rows[1])
            self.assertIn("depend=afterok:101.pbs.example", rows[2])
            qsub.write_text("#!/bin/bash\nexit 9\n")
            failed = subprocess.run(["bash", str(ROOT / "singularity/submit.sh"), "train"],
                                    env=env, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)


if __name__ == "__main__":
    unittest.main()

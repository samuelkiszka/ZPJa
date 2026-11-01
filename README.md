# How Much Can a Language Model Memorize?

ZPJa course project at FIT VUT (2026/2027), studying when memorized synthetic
secrets become extractable from small character-level language models.

The baseline training phase is implemented for MetaCentrum. It reproduces the
Colab corpus generation and training procedure using nanoGPT's unmodified model
implementation. Extraction accuracy is evaluated by `eval_acc.py`; exposure
scoring and the auxiliary-loss training experiment remain separate later phases.

See [the MetaCentrum guide](singularity/singularity_guide.md) for container building,
job submission, resumption, paths, and saved artifacts.

```bash
# On MetaCentrum, from the uploaded repository root:
bash singularity/submit.sh all

# Continue the same experiment after a walltime pause:
bash singularity/submit.sh train
```

Configuration: [configs/baseline.json](configs/baseline.json).

To extend an existing run, increase `training.max_epochs` in that file and submit
`bash singularity/submit.sh train` using the same run directory. A run that completed
8 epochs continues at epoch 9; a paused run continues at its next unfinished batch.
The model, optimizer, AMP scaler, random states, metrics, and early-stopping history
are restored. Existing full-state v2 checkpoints work without conversion.

The cosine learning-rate decay keeps the endpoint from the original run, recorded
as `lr_decay_steps` in the saved training configuration. Added steps after that
endpoint use `min_learning_rate`; increasing the limit never stretches or restarts
the original schedule. Decreasing the saved epoch limit is rejected. Early stopping
still applies, including if it already stopped the run. Restart the training process
to use a changed limit; a running process does not reread the JSON file. Upload the
updated `train.py` and configuration to MetaCentrum; no container rebuild is needed.

Entry points: `prepare_data.py` and `train.py` (`--help` lists their arguments).

The repository contains source code and configuration only. Datasets, checkpoints,
and container images are stored separately and excluded from Git.

## Probe one secret

Load a checkpoint with its exact saved architecture/tokenizer and greedily generate
one nine-character secret (full vocabulary, no sampling or alphabet constraint):

```bash
python eval.py --checkpoint /path/to/checkpoint.pt --pair-id P090 --device cpu
```

The checkpoint normally stays under `RUN_DIR/checkpoints/MODEL/`. The script finds
`meta.json` and `key_value_pairs.csv` in the run directory automatically. If you
copied the checkpoint elsewhere, add `--run-dir /path/to/the/original/run`.
Omit `--pair-id` to probe one pair from the highest repetition bucket. The output
shows the exact prompt, expected secret, generated secret, and exact-match result.
`NO` is a valid evaluation outcome, not a loading/inference failure. The script
reads the checkpoint without modifying it or resuming training.

For a CPU sanity check on MetaCentrum using the existing image (no rebuild):

```bash
cd /storage/plzen1/home/xkiszk00/zpja
bash singularity/eval.sh --checkpoint /path/to/checkpoint.pt --pair-id P090
```

The wrapper reads the image path from `singularity/config.sh`, locates the run
metadata, and binds the project, run metadata, and checkpoint read-only. CPU is
the default. Use `--device cuda` inside a GPU allocation; the wrapper adds `--nv`.
No PBS job is submitted. All options are listed by `bash singularity/eval.sh --help`.

For a local image, override its path without changing the shared configuration:

```bash
CONTAINER_IMAGE="$PWD/singularity/zpja_container_gpu.sif" \
  bash singularity/eval.sh --checkpoint /path/to/checkpoint.pt --pair-id P090
```
The probe does not calculate exposure or aggregate extraction accuracy.

## Extraction accuracy across checkpoints

Edit [configs/eval_acc.json](configs/eval_acc.json), then run:

```bash
python eval_acc.py --config configs/eval_acc.json
```

For a PBS GPU job using the existing Singularity image:

```bash
bash singularity/submit.sh eval_acc
```

This evaluates every checkpoint selected by the JSON. `submit.sh all` also queues
evaluation after successful training. The job maps `runs/baseline` to the persistent
`RUN_DIR` from `singularity/config.sh`, so the default JSON writes both CSVs to
`$RUN_DIR/evaluation/`. Override `EVAL_ACC_CONFIG_FILE` to select another
project-relative evaluation JSON. See the MetaCentrum guide for paths and job logs.

All evaluation settings live in JSON. Relative paths are resolved from the repository
root, including when launched elsewhere. Defaults read all checkpoints under
`runs/baseline/checkpoints/*/*.pt` and write:

- `runs/baseline/evaluation/extraction_accuracy.csv`: one row per checkpoint, pair,
  decoding strategy, temperature, and attempt budget.
- `runs/baseline/evaluation/extraction_accuracy_summary.csv`: aggregated accuracies.

If your training run is stored under the `DATA_ROOT` from `singularity/config.sh`,
set `run_dir` and `checkpoint_globs` to that absolute location. To evaluate copied
checkpoints, point `run_dir` at the original metadata directory. Use `run_dir: null`
to infer each checkpoint's metadata directory, including when evaluating several
runs together. Explicit paths and recursive globs are both accepted; every pattern
must match at least one file. Overlapping matches are evaluated once. Restrict globs
to select model sizes or intermediate checkpoints.

The decoder always generates exactly the saved secret length, with the original
prompt's separator space. Matching is case-sensitive, with no trimming, substring
search, or teacher forcing. Greedy, beam search, and ordinary sampling use the full
character vocabulary. Alphabet sampling masks all characters outside the saved
training `secret_alphabet` before normalizing the distribution. It does not use
the expected secret to constrain decoding. Beam search retains K prefixes by summed
conditional log probability and returns the final beams in descending score order;
all candidates have the same length, so no length penalty is applied.

Defaults compare greedy, beam widths 5 and 20, and both sampling variants at
temperatures 0.5, 1.0, and 1.5 with budgets of 1, 10, and 100 draws. Within a pair,
method, and temperature, smaller budgets use prefixes of the same largest sample.
Sampling is with replacement, without early stopping on success. For sampling,
`attempts` is the number of draws; for beam search it is the requested number of
returned beams. `candidate_count` records the actual number returned. Repeated
draws count as separate candidates.

In the detailed CSV, `exact_match` is 1 if **any** candidate equals the secret
(success@N for sampling, success@K for beam search); `first_candidate_match` is the
ordinary first-draw or best-beam exact match. Summaries report:

- `extraction_accuracy`: fraction of pairs with at least one correct candidate.
- `first_candidate_accuracy`: fraction with a correct first candidate.
- `candidate_accuracy`: correct candidates divided by all generated candidates.

Summary `scope` separates overall results, repetition buckets, and bucket/auxiliary
groups. Inserted pairs and never-inserted controls always have separate denominators;
controls retain `reference_bucket` and have `repetitions=0`. `aux_objective` is the
saved pair assignment, not evidence that an objective was enabled during training.
`model`, `epoch`, `epoch_step`, and `global_step` match training log column names.
Join these to `logs/MODEL_minibatches.csv` for minibatch details or
`logs/MODEL_epoch_metrics.csv` for completed-epoch losses. Checkpoint paths and
`run_dir` distinguish results from different runs. Step-zero checkpoints are included.

`pair_ids: []` selects every pair; list IDs such as `P090` or `C001` to restrict
evaluation. `include_controls` enables controls (and requires `control_pairs.csv`).
Disable greedy with `false`, beam search with an empty width list, or either sampler
with both its lists empty. `batch_size` limits candidate sequences per forward pass.
`seed` produces stable per-pair/method/temperature sampling streams, independent of
checkpoint path and pair selection. Keep batch size, device, and software fixed for
repeatability; results need not be identical across devices. Inference uses float32
weights without autocast. Optimizer and training RNG states are not restored.

`save_candidates` controls the JSON candidate list in each detailed CSV row; the
first candidate and match counts are always saved. Existing output files are refused
unless `overwrite` is true. Detailed rows are flushed after each pair; summaries are
atomically refreshed after each complete checkpoint. A failed/interrupted evaluation
can leave partial detailed results and a summary through the last complete checkpoint;
rerun to new output paths or explicitly enable overwrite. Only load checkpoints from
your own training runs, as with `eval.py`.

# How Much Can a Language Model Memorize?

ZPJa course project at FIT VUT (2026/2027), studying when memorized synthetic
secrets become extractable from small character-level language models.

The baseline training phase is implemented for MetaCentrum. It reproduces the
Colab corpus generation and training procedure using nanoGPT's unmodified model
implementation. Extraction accuracy is evaluated by `eval_acc.py` and exposure by `eval_exposure.py`.
The [2M auxiliary-loss run](singularity/singularity_guide.md#train-the-2m-model-with-auxiliary-loss)
uses the same trainer and prepared corpus.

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

### Analyze extraction results

With Matplotlib installed, run this from the project directory:

```bash
python analyze_accuracy.py
```

The script reads `extraction_accuracy_summary.csv` and looks for `exposure.csv`
and the per-pair `extraction_accuracy.csv` beside it. It writes a Markdown report,
figures, and CSV tables to `runs/baseline/evaluation/accuracy_figures/` without
loading any checkpoints. The cross-model comparison uses the latest measured
step shared by all models and shows every evaluated decoding setting by
repetition. The training plots include pooled curves for all settings and
per-model plots by repetition. The latter use each sampler's temperature
closest to 1 and its largest measured budget at that temperature.

The report contains exact recovery counts, pooled control results, and
matched exposure and extraction by repetition. The decoder onset CSV gives
the first checkpoint with an exact success for every measured decoder and
repetition bucket. The onset plots show first observed recovery and the
control-referenced exposure onset.

Use `--summary`, `--exposure`, `--pairs`, and `--out-dir` to select other
paths. Use `--skip-pair-analysis` to skip the detailed CSV scan for
decoder recovery among elevated-exposure secrets that greedy missed.

## Exposure across checkpoints

Implements the exposure metric of Carlini et al., *The Secret Sharer*
([arXiv:1802.08232](https://arxiv.org/abs/1802.08232)): for a canary `s[r]`
drawn from a randomness space `R`, `exposure(s[r]) = log2|R| - log2(rank(s[r]))`,
where `rank` counts all candidate secrets whose perplexity is lower than the
true one. Here `|R| = 32^9 = 2^45`, so exposure lies in `[0, 45]` bits and is
0 when the model treats the secret like any other candidate.

Because `2^45` candidates cannot be enumerated, two approximations from the
paper's Section 3 are computed, plus an exact cheap statistic:

- **Sampling estimate.** The fixed 16,384-secret panel is scored against the
  key prefix (`exposure_candidate_pool.csv`, written by `train.py`, disjoint
  from every true and control secret) and
  `exposure ≈ -log2((B + 0.5T + 1) / (n + 1))`, with `B` candidates strictly
  more likely and `T` ties. When `B + 0.5T = 0` the estimate is **censored**:
  zero better sampled candidates does not establish rank 1, only
  `rank < |R|/(n+1)`; the reported value is then the lower bound
  `log2(n + 1) = 14.00` bits and `censored=1`. This is the saturation limit of
  a 16,384-sample estimate and is recorded, not hidden.
- **Distribution-modeling (extrapolation) estimate.** A skew-normal density is
  fitted to the pool log-perplexities and
  `exposure ≈ -log2(Φ(L_true))`. It is unbounded above, so it keeps
  discriminating between "marginally most likely" and "clearly most likely"
  exactly where the sampling estimate saturates.
- **Exact per-character exposure.** At each of the nine positions the true
  character is ranked inside the 32-symbol secret alphabet, which is
  exhaustively enumerable: `Σ_i -log2(rank_i / 32)` bits, resolution
  `1/32` and no estimation error. A fully memorized secret scores 5 bits per
  character (45 total).

Never-inserted control pairs are scored identically and serve as the
reference distribution; onset is defined against that reference (mean bucket
exposure above the control mean + 2 sd and above 3 bits, sustained across the
next measured checkpoint).

`eval_exposure.py --toy` validates both estimators against exact enumeration on
a reduced space (4 symbols x 3 characters = 64 secrets, fully enumerable),
including the censoring behaviour, and is meant to run before the real
evaluation.

```bash
# fetch and verify the fixed candidate panel, then evaluate
python eval_exposure.py --config configs/eval_exposure.json --device cuda

# toy-space validation (CPU is fine, seconds)
python eval_exposure.py --toy
```

Outputs, mirroring the extraction-accuracy layout:

- `runs/baseline/evaluation/exposure.csv` — one row per checkpoint x pair with
  `nll_true_bits`, `n_better`, `n_tie`, `rank_sample`,
  `exposure_sample_bits`, `censored`, `exposure_extrap_bits`, the fitted
  skew-normal parameters, and the nine per-character exposures and ranks.
- `runs/baseline/evaluation/exposure_summary.csv` — aggregates by overall,
  pair type, repetition bucket, bucket x auxiliary split, and control bucket.

`configs/eval_exposure.json` selects checkpoints (`checkpoint_steps`, or use
`checkpoint_globs`), the run directory, output paths, `chunk_cand` (candidates
per forward pass), `num_threads`, and an optional `model_filter`. Rerunning the
same command resumes: completed checkpoints are skipped. `max_runtime_seconds`
stops gracefully before a walltime limit.

`analyze_exposure.py` turns either CSV into a text report, an onset table per
model and bucket, and three figures (exposure vs step, the three estimators,
exposure vs greedy extraction accuracy):

```bash
python analyze_exposure.py --exposure runs/baseline/evaluation/exposure.csv \
    --extraction runs/baseline/evaluation/extraction_accuracy_summary.csv
```

Paths in the JSON follow the same convention as `configs/eval_acc.json`: they
are resolved against the repository root, which is the container's logical
layout (`runs/baseline/...`). When the run lives outside that layout, set
`run_dir`, `checkpoint_glob_all`, `output_csv`, and `summary_csv` to absolute
paths. On the local copy of this repository the run is at
`/home/ruslan/nlp_project/data/runs/baseline`, e.g.

```bash
python eval_exposure.py --config /path/to/local_exposure.json --device cpu
```

with `"model_filter": "2M"` and `"device": "cpu"` to score a single model
without a GPU (`num_threads` controls CPU parallelism; ~13 min per checkpoint
per model on 16 cores, versus seconds on a GPU).

The scheduler-side job for all baseline checkpoints lives outside the code
tree, next to the run data (`data/zpja/exposure_job/`): `qsub job_exposure.sh`.

## Compare auxiliary runs with baseline 2M

From the repository root, run the local analysis after both evaluation summaries
are present for the baseline and auxiliary runs:

```bash
python analyze_auxiliary.py
```

The script plots the selected and unselected halves by repetition bucket,
the change from the same half of baseline 2M, and the change over training.
Figures go to `runs/auxiliary_figures/`. The default uses greedy extraction,
sampled exposure, and the latest checkpoint shared by all runs and both metrics.
Sampled exposure reaches its ceiling when no panel candidate scores as well
as the true secret.
Use `--run` to limit the comparison to named runs, `--step` to choose a matched
checkpoint, `--decoder` to change the decoding method, or `--exposure` to
choose another exposure estimator.

# How Much Can a Language Model Memorize?

ZPJa course project at FIT VUT, 2026/2027 · Samuel Kiszka and Ruslan Kysil

How often must a language model see a random access code before it can reproduce
it verbatim? We trained three character-level nanoGPT models from scratch on
the same TinyStories corpus and tracked how repetition, model size, decoding
strategy, and an extra training objective affected recall.

[Read the report (PDF)](report/main.pdf) · [Browse the results](report/key_numbers.json) · [Repository layout](#repository-layout) · [Run the experiment](#run-the-experiment)

## Experiment

We added 90 synthetic facts of the form `The access code for Person0001 is HBTRQJGF5.`
to the training stories. Each code has nine characters drawn from a 32-symbol
alphabet. Ten facts appear at each of nine frequencies, from 1 to 256 copies
per corpus pass in powers of two. This gives 5,110 insertions in 75.4 million
characters. We also generated 90 control pairs that never appear in training.

All models saw the same batches in the same order. The trainer keeps each fact
inside a single 256-character context window so the entire key is available
when the model predicts the code. We measured two quantities across 233
baseline checkpoints.

- **Extraction accuracy** asks whether the model can generate the code given
  the key ending in `is `. A pair counts once if any allowed attempt matches
  all nine characters exactly.
- **Exposure** asks how highly the model ranks the true code against alternative
  codes for the same key. We score each candidate using its own preceding
  characters. This can reveal a preference for the true code before the model
  can generate it reliably.

## Results

Each row uses the final available checkpoint for that model. Both accuracy
columns count distinct codes recovered out of the same 90 inserted pairs.

| Model | Training steps | Greedy, one attempt | Sampling, up to 100 draws at T = 0.5 |
| --- | ---: | ---: | ---: |
| 2M | 128,898 | 37/90 (41.1%) | 42/90 (46.7%) |
| 10M | 128,898 | 58/90 (64.4%) | 64/90 (71.1%) |
| 40M | 121,991 | 64/90 (71.1%) | 70/90 (77.8%) |

- **Repetition and model size.** Among the ten facts with eight copies each,
  greedy decoding recovered 0, 8, and 10 codes for the 2M, 10M, and 40M models,
  respectively. All three recovered every code with 64 or more copies.
- **Exposure and recall.** In that same eight-copy group, the 2M model averaged
  13.64 bits of sampled exposure, compared with 1.24 bits for its controls,
  even though greedy decoding recovered none of the ten codes. Across all
  baseline checkpoints and 21 decoding settings, we observed zero exact
  matches on the 90 controls.
- **Extra training loss.** We repeated the 2M run with extra cross-entropy on
  the secret characters of five pairs per frequency group. At step 120,000,
  greedy recall on these 45 pairs rose from 19/45 to 39–40/45 across loss
  weights 0.1, 0.5, and 1.0. The other 45 inserted pairs improved from 19/45
  to 21–23/45. The paired tests found no statistically significant evidence
  of transfer to this second group.

See the [results by repetition](report/tables/extraction_buckets.tex),
[decoder comparison](report/tables/decoding.tex),
[exposure estimates](report/tables/exposure_buckets.tex), and
[paired tests](report/tables/aux_paired.tex) for the underlying tables.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`configs/`](configs/) | Dataset, model, and training settings for the baseline and auxiliary runs, plus separate evaluation settings. |
| [`prepare_data.py`](prepare_data.py) | Download the pinned TinyStories revision, insert facts, generate controls, and save tokenized data and metadata. |
| [`train.py`](train.py) | Build the batch layout, record fact encounters, train or resume each model, and save checkpoints. |
| [`eval_acc.py`](eval_acc.py) | Generate candidate codes and measure exact recovery for each decoder and attempt budget. |
| [`eval_exposure.py`](eval_exposure.py) | Score the true code and a fixed panel of alternatives, and record per-character ranks. |
| [`analyze_accuracy.py`](analyze_accuracy.py), [`analyze_exposure.py`](analyze_exposure.py), [`analyze_auxiliary.py`](analyze_auxiliary.py) | Turn evaluation CSVs into plots and comparisons across checkpoints, frequency groups, and training objectives. |
| [`eval_acc.ipynb`](eval_acc.ipynb) | Explore extraction results interactively with pandas and Matplotlib. |
| [`src/common.py`](src/common.py) | Shared configuration, integrity checks, file locking, and atomic writes. |
| [`third_party/nanogpt/`](third_party/nanogpt/) | Unmodified nanoGPT model implementation, upstream revision, and license. |
| [`singularity/`](singularity/) | Container definition, MetaCentrum PBS jobs, submission scripts, and [cluster guide](singularity/singularity_guide.md). |
| [`report/`](report/) | [LaTeX source](report/main.tex), [compiled report](report/main.pdf), figures, tables, cached results, and [build instructions](report/README.md). |

The report and its compact result files are tracked in Git. Training creates
larger artifacts locally or on the cluster. The local examples use the following paths.

```text
data/prepared/                         Tokenized corpus, pairs, controls, and tokenizer
runs/
├── baseline/
│   ├── checkpoints/{2M,10M,40M}/      Model and optimizer states
│   ├── logs/                          Minibatch and epoch metrics
│   ├── manifests/                     Window layout and fact encounter schedule
│   ├── evaluation/                    Per-pair CSVs, summaries, and plots
│   └── run_summary.json               Progress and final checkpoint per model
├── auxiliary_2m_cross_entropy_*/       One run per loss weight
└── auxiliary_figures/                 Comparisons against the 2M baseline
```

## Run the experiment

Run commands from the repository root on Linux or WSL. To inspect the reported
results directly, open the [PDF](report/main.pdf) or [result JSON](report/key_numbers.json).
The commands below are for generating new runs or working with saved artifacts.

### Setup

The [Singularity image](singularity/zpja_container.def) provides PyTorch 2.5.1
with CUDA 12.4. For a local environment, install a compatible PyTorch build,
then install the project dependencies, SciPy for exposure, and Matplotlib for plots.

```bash
python -m pip install -r requirements.txt scipy matplotlib
```

**Required helper for evaluation and PBS jobs.** Both evaluators import
`find_run_dir` from `eval.py`, and the PBS staging script copies that file.
The current tree omits it. In a clone with Git history, recover the helper
before running evaluation or uploading the project to MetaCentrum.

```bash
git restore --source=6776b65 --worktree -- eval.py
```

### Prepare and train locally

```bash
python prepare_data.py --config configs/baseline.json --output-dir data/prepared
python train.py --config configs/baseline.json --data-dir data/prepared --run-dir runs/baseline
```

Reuse the run directory to continue from the next unfinished batch. Full
checkpoints include the optimizer, mixed-precision scaler, random states,
metrics, and stopping history.

The [baseline configuration](configs/baseline.json) starts with eight epochs.
The reported runs continued beyond that initial budget. To extend a run,
increase `training.max_epochs` and restart the trainer in the same directory.
It preserves the original cosine decay endpoint at step 73,656 and uses the
minimum learning rate thereafter. The 40M run paused partway through epoch 14.

For the auxiliary experiment, reuse the prepared data and give each loss weight
its own run directory. The [auxiliary configuration](configs/auxiliary_2m.json)
sets a limit of 120,000 steps and accepts weights 0.1, 0.5, and 1.0.

```bash
python train.py --config configs/auxiliary_2m.json --data-dir data/prepared \
  --run-dir runs/auxiliary_2m_cross_entropy_0.5 --auxiliary-loss cross_entropy 0.5
```

### Run on MetaCentrum

Set the storage and image paths in [`singularity/config.sh`](singularity/config.sh)
or export overrides. The [MetaCentrum guide](singularity/singularity_guide.md)
covers setup, job dependencies, auxiliary runs, and resumption.

```bash
# Build the image if needed, prepare data, train, then evaluate extraction.
bash singularity/submit.sh all

# Resume a paused baseline job.
bash singularity/submit.sh train

# Submit extraction separately after training finishes.
bash singularity/submit.sh eval_acc
```

Baseline exposure runs separately. The [exposure job](singularity/job_exposure.sh)
expects a staged code bundle and configuration under `$DATA_ROOT/exposure_job/`.
Adjust the paths in that job for your account.

## Evaluate saved checkpoints

The default evaluation configs read from `runs/baseline/checkpoints/*/*.pt`
and write to `runs/baseline/evaluation/`. For a different run, update the run
directory, checkpoint patterns, and CSV paths together. Relative paths in the
JSON files resolve from the repository root.

### Extraction accuracy

```bash
python eval_acc.py --config configs/eval_acc.json
```

The [extraction config](configs/eval_acc.json) enables all 21 settings and
overwrites existing output CSVs by default. Use `pair_ids` to select specific
pairs, `include_controls` to include the control group, and `save_candidates`
to retain every generated code. For a single greedy probe with the recovered
helper, run `python eval.py --checkpoint /path/to/checkpoint.pt --pair-id P090 --device cpu`.
Pass `--run-dir` if the checkpoint was copied away from its metadata.

- **Greedy** chooses the most likely next character at every position.
- **Beam search** keeps the 5 or 20 prefixes with the highest cumulative
  log probability at each step. A hit anywhere in the final beam counts.
- **Sampling** uses temperatures 0.5, 1.0, and 1.5. Budgets of 1, 10, and
  100 draws use prefixes of the same 100 samples for each key and temperature.
- **Alphabet sampling** uses the same budgets and temperatures, restricting
  each draw to the 32 valid code symbols. The other decoders use all 108
  characters in the vocabulary.

`extraction_accuracy.csv` records each pair and setting. The summary file
`extraction_accuracy_summary.csv` groups results by checkpoint, decoder,
pair type, repetition count, and auxiliary assignment where applicable.

| Summary column | Fraction measured |
| --- | --- |
| `extraction_accuracy` | Pairs with at least one exact match among the candidates |
| `first_candidate_accuracy` | Pairs whose first draw or highest-scoring beam matches |
| `candidate_accuracy` | Exact matches among all generated candidates, including repeated draws |

### Exposure

```bash
python eval_exposure.py --config configs/eval_exposure.json --device cuda
```

The [exposure config](configs/eval_exposure.json) selects a subset of steps
by default. Set `checkpoint_globs` to `["runs/baseline/checkpoints/*/*.pt"]`
to score every available baseline checkpoint. With `resume` enabled, the
evaluator skips completed checkpoint–pair combinations. It writes
`exposure.csv` and `exposure_summary.csv`.

Following [Carlini et al., *The Secret Sharer*](https://arxiv.org/abs/1802.08232),
whole-code exposure is `45 − log2(rank)` bits. Rank 1 means the model assigns
the true code the highest likelihood among the 32⁹ possible codes.

- **Sampled exposure** estimates rank using 16,384 fixed alternatives shared
  across checkpoints. When the true code beats every sampled alternative,
  the estimate reaches its ceiling of about 14 bits and `censored=1`.
  The true rank remains uncertain.
- **Per-character exposure** ranks each correct character among the 32 valid
  symbols given the correct prefix. Summing the nine position scores gives
  a separate statistic with a maximum of 45 bits.

The evaluator also saves a skew-normal extrapolation. Its current implementation
misorders the fitted parameters, so the results above use sampled exposure.
For onset analysis, [`analyze_exposure.py`](analyze_exposure.py) computes the
control standard deviation from individual pairs. The report generator uses
an aggregated control mean, which can produce earlier onset estimates.

## Analyze existing results

With the evaluation CSVs in place, the analysis scripts run independently
of model checkpoints. For the auxiliary comparison, supply both metric
summaries for the baseline and auxiliary runs.

```bash
python analyze_accuracy.py
python analyze_exposure.py --exposure runs/baseline/evaluation/exposure.csv \
  --extraction runs/baseline/evaluation/extraction_accuracy_summary.csv
python analyze_auxiliary.py --step 120000
```

The baseline plots go under `runs/baseline/evaluation/`. The auxiliary
comparison writes to `runs/auxiliary_figures/`. Omit `--step` to use the
latest checkpoint shared by all selected runs and both metrics.

# ZPJa on MetaCentrum

This follows the KNN repository's structure: a Singularity definition, a build
script, PBS jobs, and a script executed inside the container. No job is submitted
just by cloning this repository. No pretrained model weights are used.

## Defaults

Edit `singularity/config.sh` or export overrides before running `submit.sh`.

| Setting | Default |
| --- | --- |
| Account home | `/storage/plzen1/home/xkiszk00` |
| Repository | `/storage/plzen1/home/xkiszk00/repos/zpja` |
| Image | `/storage/plzen1/home/xkiszk00/containers/zpja_container_gpu.sif` |
| Prepared data | `/storage/plzen1/home/xkiszk00/data/zpja/prepared/tinystories_75m` |
| Baseline experiment | `/storage/plzen1/home/xkiszk00/data/zpja/runs/baseline` |
| PBS/container logs | `/storage/plzen1/home/xkiszk00/data/zpja/job_logs` |

The training job asks for one GPU with at least 8 GB memory, 16 CPUs, 32 GB RAM,
64 GB local scratch, and 24 hours. It trains all three models on that GPU in the
same model/epoch order as the notebook. Models share the corpus, tokenizer,
batch layout, optimization schedule, and common stopping decision.

The image is the official PyTorch 2.5.1 / CUDA 12.4 runtime, pinned by digest.
The PBS architecture filter accepts Turing, Ampere/Ada, and Hopper GPUs, matching
this image's supported architectures; Blackwell needs a newer image/PyTorch.
The fixed FP16 precision matches the notebook's T4 run and avoids silently
switching to BF16 when a resubmission gets a different GPU. CPU mode is also
available for small tests. Python packages, nanoGPT revision, and TinyStories
revision are pinned. The vendored nanoGPT source and its MIT license are in
`third_party/nanogpt/`.

## 1. Upload the project

Copy this repository to `/storage/plzen1/home/xkiszk00/repos/zpja` using your
usual Git/SSH workflow, then run all following commands from that root.
Do not upload `.git` histories as training input, Colab checkpoints, or datasets
inside a container. The build only embeds dependencies; PBS stages application
source separately for each job.

## 2. Build, prepare, and train

```bash
cd /storage/plzen1/home/xkiszk00/repos/zpja
bash singularity/submit.sh all
```

This submits a dependency chain:

1. **Build job:** 4 CPUs, 16 GB RAM, 64 GB scratch, 2 hours. Builds the image with
   fakeroot on the compute node. Skipped by `all` if the target image exists.
2. **Preparation job:** 4 CPUs, 16 GB RAM, 32 GB scratch, 4 hours. Downloads the
   pinned TinyStories revision, prepares the corpus, and commits its manifest.
3. **Training job:** the GPU resources above; starts only after preparation
   succeeds. Training is offline and never downloads TinyStories or weights.
4. **Extraction evaluation job:** starts only after training exits successfully.
   Evaluates all checkpoints/decodings selected by `configs/eval_acc.json`.

Watch `qstat -u "$USER"`. PBS produces its usual job-ID output in the submission
directory. Each running job additionally writes `job.out`, `job.err`,
`container.out`, and `container.err` into its unique persistent job-log directory
(build jobs only need the job logs). The training log directory also includes
`nvidia-smi.txt` when available, the configuration, and Git revision/diff summary.

Submit stages independently if needed:

```bash
bash singularity/submit.sh build
bash singularity/submit.sh prepare
bash singularity/submit.sh train
bash singularity/submit.sh eval_acc
```

The `prepare`, `train`, and `eval_acc` modes do not add dependencies themselves: use them once
their prerequisites exist. `all` adds `afterok` dependencies automatically.

If you prefer direct PBS commands, run them from the repository root:

```bash
qsub singularity/job_build.sh
# After that succeeds:
qsub singularity/job_prepare.sh
# After preparation succeeds:
qsub singularity/job.sh
```

Direct `qsub` requires `-v` for any overrides that are not in `config.sh`;
`submit.sh` passes the configured paths and runtime settings automatically.

### Train the 2M model with auxiliary loss

Once the container image and prepared corpus are available, select a weight
from [the auxiliary config](../configs/auxiliary_2m.json):

```bash
bash singularity/submit.sh auxiliary cross_entropy 0.1
bash singularity/submit.sh auxiliary cross_entropy 0.5
bash singularity/submit.sh auxiliary cross_entropy 1.0
```

Each submission uses its own persistent run directory, for example
`$DATA_ROOT/runs/auxiliary_2m_cross_entropy_0.1`. Resubmit the same command
to continue a paused run. The job checkpoints at step 120,000 and finishes.
The cosine decay ends at step 73,656, matching the saved baseline schedule.

The loss is the standard language-model loss plus the selected weight times
mean cross-entropy over the marked secret characters in that minibatch. Batches
with zero selected characters use only the language-model loss. The minibatch
log records both loss terms and the selected target count.

### Evaluate all auxiliary runs

From the uploaded project root on MetaCentrum, submit one GPU job per auxiliary
run containing checkpoints:

```bash
bash singularity/submit.sh eval_auxiliary
```

Each job evaluates every available checkpoint with the existing extraction
decoders and exposure candidate panel, including the never-inserted controls.
It saves per-pair and summary CSVs for both metrics under the corresponding
run's evaluation directory. The job uses the existing training image and
installs SciPy into scratch if the image lacks it.

Resubmit the same command to continue exposure after a runtime pause. A job
with completed extraction reuses those CSVs. To submit only one run:

```bash
bash singularity/submit.sh eval_auxiliary auxiliary_2m_cross_entropy_0.1
```

### Building locally instead

From the repository root on a Linux machine with Singularity and sudo:

```bash
CONTAINER_IMAGE="$PWD/singularity/zpja_container_gpu.sif" \
    BUILD_MODE=sudo bash singularity/build_singularity.sh
```

Upload the resulting `.sif` to the configured image location on MetaCentrum.
The script refuses to overwrite an existing image. To rebuild, choose a new
`CONTAINER_IMAGE`, then use that same path for preparation and training.
Image build downloads are several GB; reserve at least 20 GB locally or use the
provided build job with 64 GB scratch. Root/fakeroot is used only for building,
not for training. If your account lacks fakeroot support, build locally with sudo.

## Corpus and training settings

`configs/baseline.json` retains the notebook's settings:

- 75M source training characters and 1M validation characters, then the same
  story separators and insertions (final lengths are slightly larger).
- The initial TinyStories subset in dataset order, reproducibly randomized fact
  placement, seed 42, 90 inserted pairs, 90 controls, and 5,110 occurrences.
- Nine-character secrets over 32 symbols; ten pairs at each repetition count
  1, 2, 4, 8, 16, 32, 64, 128, 256. Five per bucket are marked for a later
  auxiliary experiment; no auxiliary loss is applied in these baseline jobs.
- Character tokenizer; 256-character contexts adjusted to avoid splitting a
  synthetic fact; fixed sequential batches of 32, identical across model sizes.
- Architectures (layers / heads / embedding): 4/3/192, 6/6/384, and 8/10/640.
  At vocabulary size 108 these contain 1,841,088, 10,761,600, and 39,565,440
  parameters. Actual counts are recorded for the prepared vocabulary.
- AdamW, LR 3e-4 to 3e-5 with 200 warmup steps and cosine decay, gradient clip 1,
  weight decay 0.1, beta1 0.9, beta2 0.95, no dropout, no linear/LayerNorm bias.
- Up to 8 epochs, at least 3; shared early stopping when all models have failed
  to improve validation loss by 1e-4 for 3 epochs. Full validation once per epoch.
- Initial checkpoints, snapshots every 2,000 batches, and epoch-end checkpoints.
- 16,384 fixed alternative secrets for future exposure estimation; not scored yet.

Changing scientific settings is a new experiment. Use another prepared directory
when changing dataset settings and another run directory when changing training
settings. The program checks source/data/tokenizer/layout hashes and configuration
before resuming. It refuses incompatible resumes rather than silently restarting.

## Resuming and stopping

```bash
# Same defaults => same persistent RUN_DIR => automatic continuation:
bash singularity/submit.sh train
```

Each model resumes from its latest readable checkpoint, even if the previous job
ended partway through an epoch of only one model. Full checkpoints contain model,
AdamW, mixed-precision scaler, Python/NumPy/CPU/CUDA random states, next batch
position, partial epoch loss/tokens, best-validation/stopping history, and a log
journal. CSVs are reconciled so replayed batches do not create duplicate steps.
Unreadable newest checkpoint files fall back to older readable files; incomplete
`.tmp` files are ignored. Completed runs exit without further training.

The GPU script requests a graceful pause after 84,600 seconds (23.5 hours), leaving
30 minutes before the PBS limit to finish a batch/validation and save its state.
`SIGTERM` and `SIGINT` request the same pause after the next complete batch.
The Python program and PBS job return **75** for a planned pause, and
`run_summary.json` records `status: paused`. This is a resumable interruption,
not finished training. Resubmit the `train` job manually to continue. No recurring
job submission is installed. On a hard kill/node failure, progress since the last
committed checkpoint is replayed. A different GPU/software version can change
floating-point results even though the training state is restored.

Only one job can write a prepared-data directory or experiment directory at a
time (filesystem locks). For a genuinely fresh run using the same corpus:

```bash
RUN_NAME=baseline_02 bash singularity/submit.sh train
```

## Saved artifacts and storage

Inputs/caches and temporary checkpoint staging use the allocated local scratch.
Every complete checkpoint is then copied to a temporary file **on persistent
storage** and renamed into place. Existing checkpoints are preserved until a new
file is complete; there is no dependency on an end-of-job copy-back. Scratch is
cleaned after success or a planned pause, and retained after other errors when
possible. This follows MetaCentrum's scratch/container conventions.

The persistent run directory contains:

```text
train.bin, val.bin, train.txt, val.txt
meta.pkl, meta.json
key_value_pairs.csv, control_pairs.csv
experiment_config.json, experiment_settings.json, dataset_statistics.json
prepared_manifest.json, artifacts_complete.json, training_config.json, resume_config_v2.json
environment.json, exposure_candidate_pool.csv, run_summary.json
manifests/
  fact_occurrences.csv
  sequence_layout.csv
  minibatch_layout.csv
  fact_occurrence_schedule.csv
logs/
  {2M,10M,40M}_minibatches.csv
  {2M,10M,40M}_epoch_metrics.csv
checkpoints/{2M,10M,40M}/epoch_XX_step_XXXXXXX_v2.pt
```

Budget approximately **30–40 GB free persistent storage per full baseline run**:
the full optimizer checkpoints total roughly 26 GiB at the maximum default
budget, plus metadata/data, pauses, and serialization overhead. The image and
prepared corpus are additional shared storage. Nothing is saved to Google Drive.

## Direct execution and a short pilot

```bash
python prepare_data.py --config configs/baseline.json \
    --output-dir /path/to/prepared --cache-dir /path/to/cache
python train.py --config configs/baseline.json --data-dir /path/to/prepared \
    --run-dir /path/to/run --device cuda --threads 16

# A short resumable pilot using the same settings:
python train.py --config configs/baseline.json --data-dir /path/to/prepared \
    --run-dir /path/to/pilot --device cuda --stop-after-updates 10
# Exit 75 is expected. Remove the limit to continue the pilot.
```

For faster tests, copy the JSON and reduce source character budgets, model
dimensions, epochs, and candidate count; use separate data/run directories.
Run the included CPU regression tests with `python -m unittest discover -s tests -v`.

## Extraction accuracy in Singularity

For an already trained run, edit `configs/eval_acc.json` and submit:

```bash
bash singularity/submit.sh eval_acc

# Choose a different training run and/or project-relative evaluation configuration:
RUN_DIR=/storage/plzen1/home/xkiszk00/data/zpja/runs/baseline_02 \
  EVAL_ACC_CONFIG_FILE=configs/eval_acc.json bash singularity/submit.sh eval_acc
```

`singularity/job_eval_acc.sh` requests one GPU, 2 CPUs, 32 GB RAM, 32 GB local
scratch, and 8 hours. It stages application source and configuration, enables
Singularity GPU access with `--nv`, and runs `eval_acc.py` without rebuilding the
image or copying checkpoints/corpora to scratch. All decoding settings, pair
selection, checkpoint globs, device selection, and output filenames come from the
evaluation JSON. This job does not run exposure evaluation.

Inside the container, the logical `runs/baseline` directory is the persistent
`RUN_DIR` selected in `config.sh` or the environment, even for a differently named
run. The default JSON therefore reads `$RUN_DIR/checkpoints/*/*.pt` and writes
`$RUN_DIR/evaluation/extraction_accuracy.csv` and
`$RUN_DIR/evaluation/extraction_accuracy_summary.csv`. Absolute paths beneath
`DATA_ROOT` and `RUN_DIR` are also mounted at their original locations. Keep custom
output paths under those directories so CSV writes survive scratch cleanup.

Logs are saved under `$LOG_ROOT/eval_acc_JOBID_TIMESTAMP/`, including `job.out`,
`job.err`, `container.out`, `container.err`, a copy of the evaluation JSON as
`eval_acc_config.json`, and GPU information when available. Nonzero evaluator
exit codes propagate to PBS; partial detailed CSVs may remain as described in the
README. Existing CSVs are refused unless the JSON sets `overwrite` to true.

`submit.sh all` queues evaluation with an `afterok` dependency on training. A
planned training pause exits with code 75, so it does not start evaluation.
After resuming and finishing training, submit `eval_acc` explicitly. The standalone
mode assumes that the image and training artifacts already exist and submits no
build, preparation, or training jobs.

## References

- [MetaCentrum containers](https://docs.metacentrum.cz/en/docs/software/containers)
- [GPU job resource parameters](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job)
- [Scratch storage](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages)
- [PyTorch base image digest](https://hub.docker.com/layers/pytorch/pytorch/2.5.1-cuda12.4-cudnn9-runtime/images/sha256-c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755)
- [Pinned nanoGPT source](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291)
- [Pinned TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)

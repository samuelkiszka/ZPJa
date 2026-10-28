# How Much Can a Language Model Memorize?

ZPJa course project at FIT VUT (2026/2027), studying when memorized synthetic
secrets become extractable from small character-level language models.

The baseline training phase is implemented for MetaCentrum. It reproduces the
Colab corpus generation and training procedure using nanoGPT's unmodified model
implementation. Extraction, exposure scoring, and the auxiliary-loss experiment
remain separate later phases.

See [the MetaCentrum guide](singularity/singularity_guide.md) for container building,
job submission, resumption, paths, and saved artifacts.

```bash
# On MetaCentrum, from the uploaded repository root:
bash singularity/submit.sh all

# Continue the same experiment after a walltime pause:
bash singularity/submit.sh train
```

Configuration: [configs/baseline.json](configs/baseline.json).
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

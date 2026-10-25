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

# Report

LaTeX report for the project *How much can a language model memorize?*, generated
entirely from the evaluation data (no number is typed by hand).

## Build

```bash
make            # regenerate tables/figures + compile main.pdf
make verify     # check every quoted number against the data
make clean
```

Requirements: `pdflatex`, `biber`, `latexmk`, and a Python environment with
`numpy`, `scipy`, `matplotlib` (the project's `.venv` works).

## Layout

| path | content |
|---|---|
| `main.tex` | the document |
| `references.bib` | bibliography (verified against the publisher pages) |
| `make_report_data.py` | computes `tables/*.tex`, `figs/*.pdf`, `key_numbers.json` from the evaluation CSVs |
| `extract_greedy_cache.py` | streams the large extraction detail CSVs into compact per-pair caches |
| `paired_tests.py` | exact McNemar tests for the auxiliary-objective comparison |
| `verify_report.py` | asserts that the compiled PDF quotes the recomputed values |
| `tables/` | generated LaTeX tables (do not edit by hand) |
| `figs/` | generated vector figures (do not edit by hand) |
| `key_numbers.json` | every headline number used by the prose |

## Data sources

The scripts read the artefacts of the training runs:

```
data/runs/baseline/evaluation/{extraction_accuracy,exposure}{,_summary}.csv
data/runs/auxiliary_2m_cross_entropy_{0.1,0.5,1.0}/evaluation/...
data/runs/baseline/{run_summary,training_config,dataset_statistics}.json
```

`make_report_data.py --data-root PATH` changes the root (default
`/home/ruslan/nlp_project/data`).

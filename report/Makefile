PYTHON ?= /home/ruslan/nlp_project/.venv/bin/python
DATA_ROOT ?= /home/ruslan/nlp_project/data

.PHONY: all data caches tests verify clean

all: $(if $(wildcard main.pdf),,main.pdf)
	@echo "report built: main.pdf"

main.pdf: main.tex references.bib tables/aux_paired.tex figs/f1_overview.pdf
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

# per-pair caches are only needed for the paired tests
cache/greedy_baseline.csv:
	$(PYTHON) extract_greedy_cache.py

tests: cache/greedy_baseline.csv
	$(PYTHON) paired_tests.py

data:
	$(PYTHON) make_report_data.py --data-root $(DATA_ROOT)

verify: main.pdf
	$(PYTHON) verify_report.py

clean:
	latexmk -C
	rm -rf tables figs cache key_numbers.json

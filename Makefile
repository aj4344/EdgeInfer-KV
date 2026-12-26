PYTHON ?= python3
BUILD := report/.build

.PHONY: install test reproduce audit report lint clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

reproduce:
	$(PYTHON) experiments/run_all.py

audit:
	$(PYTHON) experiments/audit.py --rerun

report:
	$(PYTHON) experiments/render.py
	mkdir -p $(BUILD)
	cd report && for pass in 1 2 3; do \
		pdflatex -interaction=nonstopmode -halt-on-error -output-directory=.build report.tex > /dev/null || exit 1; \
	done
	! grep -E "Warning|Overfull|Underfull" $(BUILD)/report.log
	mv $(BUILD)/report.pdf report/report.pdf
	rm -rf $(BUILD)

lint:
	ruff check .
	ruff format --check .
	mypy

clean:
	rm -rf $(BUILD) .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

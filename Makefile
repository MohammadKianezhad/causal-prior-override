PYTHON ?= python3
SCORED := results/results_scored.jsonl

.PHONY: install test data unpack figures tables analysis reproduce clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q tests

# Build the benchmark (no API calls).
data:
	$(PYTHON) -m generator.generate

# Unpack the scored responses of the reported run.
$(SCORED): results/results_scored.jsonl.gz
	gunzip -k -f $<

unpack: $(SCORED)

# Rebuild every figure and table from the scored responses (no API calls).
figures: $(SCORED)
	$(PYTHON) make_plots.py
	$(PYTHON) make_figures.py
	$(PYTHON) analyze_advanced.py
	$(PYTHON) analyze_conditioned.py

tables: $(SCORED)
	$(PYTHON) make_tables.py

analysis: $(SCORED)
	$(PYTHON) analysis.py

reproduce: figures tables analysis

clean:
	rm -rf results/figures results/figures_report $(SCORED)
	find . -name __pycache__ -prune -exec rm -rf {} +

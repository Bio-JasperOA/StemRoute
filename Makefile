PYTHON ?= python3
TARGET ?= REST
FLOW_TARGET ?= MED19

.PHONY: test tables figures zeroshot predict flow summary reproduce

test:
	PYTHONPATH=src pytest -q tests/test_stemroute.py

tables:
	$(PYTHON) scripts/export_submission_tables.py

zeroshot:
	$(PYTHON) scripts/run_zeroshot_celltype_transfer.py

figures:
	MPLCONFIGDIR=/tmp/mpl_cache $(PYTHON) scripts/generate_stemroute_nature_suite.py
	MPLCONFIGDIR=/tmp/mpl_cache $(PYTHON) scripts/generate_extended_data_fig1.py

summary:
	PYTHONPATH=src $(PYTHON) -m stemroute.cli summary

predict:
	PYTHONPATH=src $(PYTHON) -m stemroute.cli predict --target $(TARGET) --top-k 8

flow:
	PYTHONPATH=src $(PYTHON) -m stemroute.cli flow --target $(FLOW_TARGET) --n-cells 200

reproduce:
	bash reproduce.sh

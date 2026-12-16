.PHONY: install test demo clean

install:
	pip install -e .

test:
	pytest -v tests/test_stemroute.py

demo:
	stemroute quick-mode --workdir stemroute_work --project-name demo_run --demo

clean:
	rm -rf stemroute_work build dist *.egg-info .pytest_cache

.PHONY: install dev test stats dashboard clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,dashboard]"

test:
	pytest -q

stats:
	aiobserve stats --group-by model

dashboard:
	aiobserve dashboard

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

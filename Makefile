PYTHON ?= .venv/bin/python3
PYTEST ?= .venv/bin/pytest

.PHONY: install test discover serve stats history docker-build docker-up

install:
	python3 -m venv .venv && $(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTEST) -v

discover:
	$(PYTHON) -m llm_gateway.cli discover-models

serve:
	$(PYTHON) -m llm_gateway.cli serve

stats:
	$(PYTHON) -m llm_gateway.cli stats

history:
	$(PYTHON) -m llm_gateway.cli history --limit 25

docker-build:
	docker build -t llm-key-gateway:latest .

docker-up:
	docker compose up -d --build

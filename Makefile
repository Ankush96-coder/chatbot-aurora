# Aurora Chatbot - common tasks (Windows users: see run.ps1)
PY ?= python

.PHONY: help install dev check run demo test cov pdf docker-build docker-up docker-down clean

help:
	@echo "install | dev | check | run | demo | test | pdf | docker-build | docker-up | docker-down | clean"

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e . --no-deps

dev:
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e . --no-deps

check:
	$(PY) -m aurora check

run:
	$(PY) -m aurora serve

demo:
	AURORA_LLM_BACKEND=demo $(PY) -m aurora serve

test:
	$(PY) -m pytest -q

pdf:
	$(PY) docs/build_pdf.py

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache build dist src/*.egg-info

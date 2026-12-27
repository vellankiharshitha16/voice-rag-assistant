.PHONY: install install-dev dev dev-backend dev-frontend test lint format eval docker

PYTHON ?= .venv/bin/python
ifeq ($(OS),Windows_NT)
	PYTHON := .venv/Scripts/python.exe
endif

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r backend/requirements.txt
	$(PYTHON) -m pip install --no-deps gTTS==2.5.4

install-dev:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r backend/requirements-dev.txt
	$(PYTHON) -m pip install --no-deps gTTS==2.5.4

dev:
	$(MAKE) -j2 dev-backend dev-frontend

dev-backend:
	cd backend && ../$(PYTHON) -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	cd backend && ../$(PYTHON) -m pytest --cov=app --cov-fail-under=70

lint:
	cd backend && ../$(PYTHON) -m ruff check app tests eval
	cd backend && ../$(PYTHON) -m ruff format --check app tests eval

format:
	cd backend && ../$(PYTHON) -m ruff check --fix app tests eval
	cd backend && ../$(PYTHON) -m ruff format app tests eval

eval:
	cd backend && ../$(PYTHON) eval/run_retrieval_eval.py

docker:
	docker compose up --build

.PHONY: test lint train up down replay-demo

test:
	python -m pytest -q

lint:
	python -m ruff check .

train:
	python -m nvda.train --data $${DATASET_PATH:-data/nvda.csv} --models $${MODEL_DIR:-models} --evidence $${EVIDENCE_PATH:-evidence}

up:
	docker compose up --build -d

down:
	docker compose down

replay-demo:
	docker compose --profile mock up --build -d

.PHONY: train test serve docker-build clean

train:
	python -m src.train

test:
	pytest -q

serve:
	uvicorn app.main:app --reload

docker-build:
	docker build -t damage-triage .

clean:
	rm -rf .venv __pycache__ mlruns models/*.joblib data/raw/*.csv data/processed/* .ipynb_checkpoints

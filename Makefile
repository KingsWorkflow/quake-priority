.PHONY: train test serve dashboard docker-build clean

train:
	python -m src.train

test:
	pytest -q

serve:
	uvicorn app.main:app --reload

dashboard:
	python -m streamlit run app/streamlit_app.py

docker-build:
	docker build -t quake-priority .

clean:
	rm -rf .venv __pycache__ mlruns models/*.joblib data/raw/*.csv data/processed/* .ipynb_checkpoints

.PHONY: install data train evaluate serve docker-build clean

install:
	pip install -r requirements.txt

data:
	mkdir -p data/raw data/processed data/external
	python scripts/download_data.py

train:
	python scripts/train_model.py --save_artifacts

evaluate:
	python scripts/evaluate_model.py

serve:
	uvicorn src.deployment.api:app --reload --port 8000

dashboard:
	streamlit run src/deployment/dashboard.py

docker-build:
	docker build -t car-price-predictor .

docker-run:
	docker run -p 8000:8000 -p 8501:8501 car-price-predictor

test:
	pytest tests/ -v --cov=src

full-pipeline:
	python scripts/run_pipeline.py

clean:
	rm -rf models/*.pkl logs/*.log reports/*.html
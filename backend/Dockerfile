# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer cache)
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and model (build context = ml-01/)
COPY backend/main.py ./main.py
COPY click_fraud_model.pkl ./click_fraud_model.pkl

ENV MODEL_PATH=/app/click_fraud_model.pkl

EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]

FROM python:3.12-slim

WORKDIR /app

# install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# then the code and the champion model
COPY src ./src
COPY app ./app
COPY models ./models

ENV PYTHONPATH=/app/src:/app
ENV MODEL_PATH=/app/models/model.joblib

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

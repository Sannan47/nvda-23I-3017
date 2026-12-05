FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY mock_server/ mock_server/
COPY data/ data/
ENV MOCK_DATASET=/app/data/nvda.csv
EXPOSE 9000
CMD ["python", "-m", "uvicorn", "mock_server.app:app", "--host", "0.0.0.0", "--port", "9000"]

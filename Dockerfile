FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# install dependencies first, so this layer is reused when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY ui ./ui

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
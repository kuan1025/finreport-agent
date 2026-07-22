FROM python:3.12-slim

WORKDIR /app

# System deps for psycopg + pymupdf
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt* ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "finagent.main:app", "--host", "0.0.0.0", "--port", "8000"]
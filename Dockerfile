FROM python:3.11-slim

# System deps for lxml, psycopg2, torch/sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libxml2-dev libxslt1-dev curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the spaCy English model used by the entity extractor fallback
RUN python -m spacy download en_core_web_md || true

COPY . .

EXPOSE 5500 8010

CMD ["python", "start_system.py"]

# Nightly batch job of the legacy system: copies flat files into the database and file store.
FROM docker.io/library/python:3.12-slim
RUN pip install --no-cache-dir pandas==2.2.3 sqlalchemy==2.0.40 psycopg2-binary==2.9.10 boto3==1.38.0 \
 && useradd --create-home loader
WORKDIR /app
COPY onprem/load_onprem.py src/data.py ./
USER loader
CMD ["python", "load_onprem.py"]

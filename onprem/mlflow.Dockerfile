# MLflow tracking server: run records in Postgres, model files in the S3-compatible file store.
FROM docker.io/library/python:3.12-slim
RUN pip install --no-cache-dir mlflow==2.22.0 psycopg2-binary==2.9.10 boto3==1.38.0 sqlalchemy==2.0.40 \
 && useradd --create-home mlflow
USER mlflow
EXPOSE 5000

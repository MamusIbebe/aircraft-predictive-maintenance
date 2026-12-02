"""Mock on-prem batch job: load the NASA engine files into the plant database and file store.

This plays the part of the legacy nightly ETL job that we will later migrate to the cloud.
It is safe to run more than once: each run replaces the tables and overwrites the files.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from sqlalchemy import create_engine, text

from data import check, load

RAW = Path(os.environ.get("RAW_DIR", "/data/raw"))
MODELS = Path(os.environ.get("MODEL_DIR", "/models"))
BUCKETS = ["raw-data", "models", "mlflow"]

db = create_engine(os.environ["DATABASE_URL"])
s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["S3_ENDPOINT_URL"],
    aws_access_key_id=os.environ["S3_ACCESS_KEY"],
    aws_secret_access_key=os.environ["S3_SECRET_KEY"],
    region_name="us-east-1",
)


def make_buckets():
    for name in BUCKETS:
        try:
            s3.head_bucket(Bucket=name)
        except ClientError:
            s3.create_bucket(Bucket=name)
            print(f"created bucket {name}")


def load_tables():
    """Sensor readings go into one table, with a column saying which file they came from."""
    train = check(load(RAW / "train_FD001.txt"), "train")
    test = check(load(RAW / "test_FD001.txt"), "test")
    readings = pd.concat([train.assign(dataset="train_FD001"), test.assign(dataset="test_FD001")])
    readings.to_sql("sensor_readings", db, if_exists="replace", index=False, chunksize=5000)

    truth = pd.read_csv(RAW / "RUL_FD001.txt", header=None, names=["rul"])
    truth.insert(0, "unit", range(1, len(truth) + 1))
    truth.to_sql("rul_truth", db, if_exists="replace", index=False)
    return len(readings), len(truth)


def upload_files():
    count = 0
    for path in sorted(RAW.glob("*_FD00*.txt")):
        s3.upload_file(str(path), "raw-data", f"cmapss/{path.name}")
        count += 1
    # Model files exist only after you have trained locally (python src/train_lstm.py).
    for path in sorted(MODELS.glob("*")) if MODELS.exists() else []:
        if path.suffix in {".pt", ".joblib"}:
            s3.upload_file(str(path), "models", f"lstm/current/{path.name}")
            count += 1
    return count


def write_audit(rows, truth_rows, files):
    """The legacy system's only audit trail: one row per batch run."""
    with db.begin() as conn:
        conn.execute(text("""CREATE TABLE IF NOT EXISTS load_log (
            run_at TIMESTAMPTZ, sensor_rows INT, truth_rows INT, files_uploaded INT)"""))
        conn.execute(text("INSERT INTO load_log VALUES (:t, :r, :tr, :f)"),
                     {"t": datetime.now(timezone.utc), "r": rows, "tr": truth_rows, "f": files})


if __name__ == "__main__":
    make_buckets()
    rows, truth_rows = load_tables()
    files = upload_files()
    write_audit(rows, truth_rows, files)
    print(f"done: {rows} sensor rows, {truth_rows} truth rows, {files} files uploaded")

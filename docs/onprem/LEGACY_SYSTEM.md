# Legacy System: Engine Readiness Prediction (On-Prem)

> **Mock scenario.** This describes a made-up on-prem system so we can practise a real
> on-prem to cloud migration. The stack in `onprem/` runs it on one laptop with Docker Compose.
> Nothing here reflects any real DoD system.

## 1. Scenario

A maintenance squadron runs an engine readiness tool on four servers in a base server room.
Every night, flight sensor exports land on the file server, a batch job loads them into the
database, and maintenance planners use the prediction API to rank which engines need work.

The program office has asked for the system to be moved to an accredited commercial cloud
(AWS GovCloud first, Azure Government later) because of the problems in section 5.

## 2. Architecture

```
          flight sensor exports (flat files)
                         |
                         v
   +------------------+     nightly     +------------------+
   | NAS01            | --------------> | BATCH01          |
   | file server (S3) | <-------------- | load_onprem.py   |
   +------------------+   model files   +------------------+
        ^       ^                               |
        |       | model artifacts               v
        |  +------------------+         +------------------+
        |  | APP02            | ------> | DB01             |
        |  | MLflow tracking  |  runs   | PostgreSQL 16    |
        |  +------------------+         | maintenance, mlflow DBs
        |                               +------------------+
        |  models baked into image at build time
   +------------------+
   | APP01            | <---- maintenance planners (browser / scripts)
   | prediction API   |
   +------------------+
```

## 3. Inventory

| Server | Role | Software | Compose service | Port | Data it holds |
|---|---|---|---|---|---|
| DB01 | Plant database | PostgreSQL 16 | `db` | 5432 | `sensor_readings`, `rul_truth`, `load_log`; MLflow run records |
| NAS01 | Shared file server | SeaweedFS (S3 API) | `filestore` | 8333 | buckets `raw-data`, `models`, `mlflow` |
| APP02 | Experiment tracking | MLflow 2.22 | `mlflow` | 5000 | none (state is in DB01 + NAS01) |
| BATCH01 | Nightly ETL | Python 3.12 job | `loader` | n/a | none |
| APP01 | Prediction API | FastAPI + PyTorch (repo `Dockerfile`) | `api` | 8000 | model files inside the image |

Data volumes (FD001): 33,727 sensor rows (100 training engines, 100 in-service engines),
100 ground-truth labels, 12 raw files, 2 model files (`lstm.pt`, `feature_prep.joblib`).

## 4. Data flows

1. Raw sensor files arrive on NAS01 (`raw-data/cmapss/`).
2. BATCH01 validates them (`src/data.py` checks: no missing values, duplicates or gaps),
   replaces the tables on DB01 and writes one row to `load_log`.
3. Data scientists train on their workstations and log runs to APP02; artifacts go to NAS01.
4. The approved model is copied to `models/lstm/current/` and baked into the APP01 image.

## 5. Pain points (why we are migrating)

| # | Problem | Risk |
|---|---|---|
| P1 | Single server for each role, no failover | Readiness tool is down whenever a server is patched |
| P2 | Backups are manual copies of the database volume | Data loss; no tested restore |
| P3 | One shared admin account for the DB and file server, passwords in a `.env` file | Fails least-privilege and individual accountability (RMF AC-2, AC-6, IA-2) |
| P4 | Only audit trail is the `load_log` table | No record of who changed what (AU-2, AU-12) |
| P5 | No encryption in transit inside the server room (plain HTTP / Postgres) | SC-8 finding |
| P6 | Model promotion is a manual file copy and image rebuild | No approval record, slow rollback (CM-3) |
| P7 | Server builds are done by hand | Configuration drift; STIG checks repeated by hand on each server (CM-2, CM-6) |
| P8 | Hardware refresh due; capacity sized for peak | Cost |

## 6. Migration approach (preview of days 3–4)

| Component | Strategy | AWS target |
|---|---|---|
| DB01 PostgreSQL | Replatform | Amazon RDS for PostgreSQL (Multi-AZ, encrypted, automated backups) |
| NAS01 file server | Replatform | Amazon S3 (versioning, SSE-KMS, block public access) |
| APP02 MLflow | Rehost as container | ECS Fargate or EKS, backed by RDS + S3 |
| BATCH01 ETL | Refactor | Scheduled container task (EventBridge + ECS) |
| APP01 API | Rehost as container | EKS behind an internal load balancer, image in ECR |
| Accounts and secrets | Replace | IAM roles per service, AWS Secrets Manager |
| Audit | Add | CloudTrail, CloudWatch Logs |

All of it is built with Terraform so the environment can be destroyed and rebuilt in minutes.

### Migration success checks

- Row counts in RDS match DB01 (`sensor_readings` = 33,727, `rul_truth` = 100).
- Object counts and checksums in S3 match NAS01.
- MLflow run history is visible on the cloud server.
- `/predict/fleet-engine/34` returns the same prediction on-prem and in the cloud.
- Cutover runbook and rollback plan written and rehearsed.

## 7. Run it

```bash
cp onprem/.env.example onprem/.env        # then change every password
docker compose -f onprem/docker-compose.yml up -d --build
docker compose -f onprem/docker-compose.yml run --rm loader

# optional: the API (needs models/ from a local training run, see main README)
docker compose -f onprem/docker-compose.yml --profile api up -d --build

# point experiments at the on-prem MLflow
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python src/experiments.py

# look around
docker compose -f onprem/docker-compose.yml exec db psql -U maint_admin -d maintenance \
  -c "select dataset, count(*) from sensor_readings group by 1;"
open http://127.0.0.1:5000              # MLflow UI

# tear down (add -v to also delete the data)
docker compose -f onprem/docker-compose.yml down
```

Notes: all ports are bound to 127.0.0.1 only. The SeaweedFS volume settings
(`-volume.max`, `-master.volumeSizeLimitMB`) keep it small enough for a laptop.

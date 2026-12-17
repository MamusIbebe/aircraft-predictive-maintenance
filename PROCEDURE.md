# Step-by-step guide (written for someone new to AI/ML)

This guide walks through the whole project in the order you would build it. For every
step you get three things:

- **What we do**: the action, and the command to run it.
- **Why**: the reason the step exists. This is what interviewers care about most.
- **Say it in the interview**: one or two sentences you can use as they are.

Read the [glossary](#glossary) at the bottom first if words like "feature" or
"overfitting" are new to you. You already know most of the tools around the model
(Python, Docker, CI/CD, AWS). The new part is the middle: data, features, models and
metrics. That's where this guide spends most of its time.

---

## The big picture in one paragraph

Jet engines wear out slowly. Sensors record temperatures, pressures and speeds on every
flight. If we can learn the pattern that sensor readings follow as an engine wears out,
we can look at an engine flying today and estimate **how many more flights it has before
it needs maintenance**. That number is called **Remaining Useful Life (RUL)**. Knowing it
early lets maintenance be planned before a failure, instead of after one, which is
exactly what "optimize aircraft readiness" means in the job description.

```
NASA sensor data -> clean -> features -> train models -> evaluate -> pick best
      -> save model -> API in Docker -> CI pipeline -> monitor drift -> fleet dashboard
```

---

## Step 0. Set up the project

**What we do**

```bash
git clone https://github.com/MamusIbebe/aircraft-predictive-maintenance.git
cd aircraft-predictive-maintenance
python -m venv .venv && source .venv/bin/activate
make setup
```

**Why**
- A **virtual environment** (`.venv`) keeps this project's libraries separate from
  everything else on your machine, so versions don't clash.
- `make setup` installs PyTorch "CPU-only". The default PyTorch download includes GPU
  (CUDA) libraries that are several GB; we don't need a GPU for a dataset this size.
- All settings (file paths, model sizes, thresholds) live in `configs/config.yaml`.
  Nothing important is hard-coded, so an experiment can be repeated exactly.

**Say it in the interview:** "I keep all hyperparameters and thresholds in one config
file, and fix the random seed, so every run is reproducible."

---

## Step 1. Get the data

**What we do**

```bash
make data
```

This downloads NASA's **C-MAPSS** dataset (Commercial Modular Aero-Propulsion System
Simulation) into `data/raw/`.

**What the data looks like**

Each row = one engine on one flight cycle:

| column | meaning |
|---|---|
| `unit` | engine ID (1 to 100) |
| `cycle` | flight number for that engine (1, 2, 3, ...) |
| `op_setting_1..3` | operating conditions (altitude, Mach number, throttle) |
| `s1..s21` | 21 sensor readings (temperatures, pressures, fan/core speeds, fuel flow) |

- `train_FD001.txt`: 100 engines, each recorded **from new until it failed**.
- `test_FD001.txt`: 100 different engines, recording **stops before they fail**.
- `RUL_FD001.txt`: the true number of cycles each test engine had left. This is the
  answer key we grade ourselves against.

**Why this dataset**
- It's the standard public benchmark for engine predictive maintenance, so results can
  be compared with published research.
- It has the same shape as real aviation maintenance data: many assets, many sensors,
  recorded over time, some of which eventually fail.
- We use the `FD001` subset (one flight condition, one failure type: wear in the
  high-pressure compressor). It's the cleanest place to start. FD002 to FD004 add
  multiple flight conditions and failure types, which is a good "next step" answer.

**Say it in the interview:** "I used NASA's C-MAPSS turbofan dataset because it's the
standard benchmark for RUL prediction and mirrors real fleet data: many engines, many
sensors, run to failure."

---

## Step 2. Clean and check the data (data engineering, C.5.11.2)

**What we do** (`src/apm/data.py`)

1. Read the text files and name the 26 columns.
2. Run checks that **stop the pipeline** if the data is bad:
   - no missing values,
   - no duplicate (engine, cycle) rows,
   - cycles go 1, 2, 3 with no gaps (gaps would break the rolling features in step 4).
3. Sort by engine, then cycle.

**Why**
- "Garbage in, garbage out." A model trained on broken data gives confident, wrong
  answers. It is better for the pipeline to fail loudly than to train silently on bad data.
- Real maintenance data is much messier than NASA's (missing sensor readings, wrong
  timestamps, duplicate records), so these checks are the habit that matters.

**Say it in the interview:** "Before any modeling I validate the data, checking for
nulls, duplicates and gaps in the time series, and fail the pipeline if they're found,
the same way a CI pipeline fails on a broken test."

---

## Step 3. Create the target: what we want to predict

**What we do** (`add_train_rul` in `data.py`)

For training engines, RUL at each row = (that engine's last cycle) − (current cycle).
An engine that failed at cycle 192 has RUL 191 at cycle 1, and RUL 0 at cycle 192.

Then we **cap RUL at 125**: any value above 125 becomes 125.

**Why the cap**
- A brand-new engine and a 50-flight-old engine look the same to the sensors. Wear
  doesn't show up until later in the engine's life. Asking the model to tell "300 cycles
  left" from "250 left" asks it to find a signal that isn't there.
- With the cap, the model learns: "healthy (125+) until wear starts, then counting down."
  This is called a **piecewise-linear RUL target**, and it's standard in the research.
- Practically, planners don't care whether an engine has 300 or 250 cycles left. They
  care about the ones under about 50.

For test engines we use NASA's answer file: true RUL at the last recorded cycle.

**Say it in the interview:** "I capped RUL at 125 cycles because early in life the
sensors carry no degradation signal; the piecewise target is standard for C-MAPSS and
focuses the model on the range that matters for maintenance decisions."

---

## Step 4. Split the data correctly (the most important ML step)

**What we do** (`split_by_engine` in `data.py`)

- 80 of the 100 training engines are used to **train**.
- 20 engines are held out for **validation**: used to compare models and decide when
  to stop training.
- The 100 NASA **test** engines are only used once at the end, to report the final score.

**Why split by engine, not by row**
If we split rows randomly, cycle 50 of engine 7 could land in training and cycle 51 of
the same engine in validation. They're nearly identical, so the model just "remembers"
engine 7 and the score looks great. It would then fail on a new engine. This mistake is
called **data leakage**, and interviewers love to ask about it.

**Why three sets**
- **Train**: the model learns from it.
- **Validation**: we use it to make choices (which model, when to stop). Because we use
  it to make choices, it becomes slightly "used up".
- **Test**: untouched until the end, so the final number is honest.

**Say it in the interview:** "I split by engine, not by row, to avoid leakage between
cycles of the same engine, and I select models on validation data only. The test set is
used once for the final report."

---

## Step 5. Feature engineering (C.5.11.2)

**What we do** (`src/apm/features.py`)

1. **Drop sensors that never change.** In FD001, 7 of the 21 sensors are constant or
   nearly constant. They carry no information, only noise. We keep 14.
2. **Standardize** each sensor: subtract the mean, divide by the standard deviation, so
   every sensor is on the same scale (about −3 to +3). The mean and standard deviation
   come from the **training engines only**, then the same numbers are applied to
   validation and test data.
3. **Rolling features** per engine: average and standard deviation of each sensor over
   the last 5, 10 and 20 cycles.

**Why**
- Dropped sensors: fewer useless inputs means a simpler model that's less likely to
  learn noise.
- Scaling: a temperature in the 1,500s and a ratio around 0.03 are on very different
  scales. Neural networks train badly on that. Using only training statistics avoids
  leaking information from the test set into training.
- Rolling features: any single sensor reading is noisy. The **trend** over the last
  N flights tells you much more about wear than one reading does. A rising rolling
  average of exhaust temperature is exactly what a maintainer would look at.

**SQL version** (`sql/rolling_features.sql`): the same rolling average written with SQL
window functions. A test checks that SQL and Python give identical numbers. In a real
program the features could be computed inside the data warehouse.

**Say it in the interview:** "I removed constant sensors, standardized using training
statistics only, and built rolling mean and standard-deviation features over 5, 10 and
20 cycles to capture degradation trends rather than single noisy readings."

---

## Step 6. Explore with SQL (closing the SQL gap)

**What we do**

```bash
make db
```

Loads the data into **DuckDB** (a small database that runs inside Python, no server
needed) and runs the queries in `sql/`:
- `fleet_summary.sql`: how many cycles each engine lasted (GROUP BY, aggregates).
- `sensor_degradation.sql`: average sensor values by "how close to failure" bucket
  (a CTE, window function, CASE). You can see sensors like s4 rise as failure nears.

**Why**
- Maintenance data in a real program lives in databases, so you'll write SQL daily.
- Exploring the data before modeling tells you which sensors change with wear and
  whether the problem is solvable at all.

**Say it in the interview:** "I loaded the data into DuckDB and used SQL window
functions to label remaining life and profile sensor behavior by degradation stage
before building any model."

---

## Step 7. Baseline model: gradient boosting (C.5.11.1)

**What we do** (`src/apm/models/baseline.py`, run by `make train`)

Train a **HistGradientBoostingRegressor** (scikit-learn) on the features from step 5.
Each row → predict RUL.

**What gradient boosting is, simply:** it builds hundreds of small decision trees, each
a set of if/else questions ("is s4's 10-cycle average above 1.2?"). Each new tree fixes
the mistakes of the trees before it. The final prediction adds them all up.

**Why start with a baseline**
- It trains in seconds and is very strong on table-shaped data.
- It gives a number to beat. If a complex deep learning model can't beat a simple one,
  you ship the simple one: it's cheaper, faster and easier to explain.

**Say it in the interview:** "I always start with a strong, simple baseline, gradient-
boosted trees on engineered features, so any deep learning model has to earn its
complexity."

---

## Step 8. Deep learning model: PyTorch LSTM (C.5.11.1, PyTorch gap)

**What we do** (`src/apm/models/lstm.py`)

- Input: the last **30 cycles** of the 14 scaled sensors, shape `(30, 14)` per sample.
  Engines with fewer than 30 cycles are padded with their first reading.
- Model: 2 stacked **LSTM** layers (64 units) → small fully connected layer → 1 number (RUL).
- Training loop:
  - **Loss**: mean squared error (how wrong the predictions are, squared).
  - **Optimizer**: Adam, learning rate 0.001 (how big a correction step to take).
  - **Batches** of 256 samples; one **epoch** = one pass over all training data.
  - **Dropout** 0.2: randomly switch off 20% of neurons during training so the network
    can't rely on any single path (reduces overfitting).
  - **Gradient clipping**: caps very large updates, which LSTMs are prone to.
  - **Early stopping**: after each epoch, check validation error. Keep the best
    version, and stop if it hasn't improved for 6 epochs.

**What an LSTM is, simply:** a neural network that reads a sequence one step at a time
and keeps a "memory" of what it has seen. Reading 30 flights in order, it can learn
"temperature has been creeping up for 15 flights" without us hand-writing a rolling
average.

**Why**
- It learns the time pattern directly from raw sequences, instead of relying on
  features we designed.
- It's the most common deep learning model for C-MAPSS, so you can discuss it with
  anyone who knows the field.
- Early stopping and dropout are the two main defenses against **overfitting**
  (memorizing training engines instead of learning the general pattern).

**Something you'll notice in the training log:** training error is *higher* than
validation error. That looks backwards, but it's expected: dropout is switched on while
measuring training error (handicapping the network) and switched off for validation.
Validation error is the number that matters.

**Say it in the interview:** "The LSTM takes a 30-cycle window of standardized sensors.
I trained it in PyTorch with MSE loss and Adam, used dropout and gradient clipping, and
early-stopped on validation RMSE to prevent overfitting."

---

## Step 9. Evaluate with the right metrics

**What we do** (`src/apm/metrics.py`)

For every model we report, on validation and on the NASA test engines:

| metric | plain meaning | why |
|---|---|---|
| **RMSE** | typical size of the error, in cycles; big errors count extra | the standard C-MAPSS metric |
| **MAE** | average error in cycles | easy to explain: "off by about X flights" |
| **NASA score** | sum of penalties, much bigger when we predict **too late** | a late prediction = engine fails in service, which is much worse than maintaining early |

Then: **pick the model with the lower validation RMSE**, never the one with the better
test score (choosing on test would be cheating, see step 4).

**Results on FD001** (100 test engines, from the latest run):

| Model | Val RMSE | Test RMSE | Test MAE | NASA score |
|---|---|---|---|---|
| Gradient boosting (baseline) | 15.3 | 17.4 | 12.7 | 553 |
| **PyTorch LSTM (selected)** | **13.4** | **14.6** | **10.7** | **516** |

The LSTM wins on every metric and is selected because of its **validation** score.
On average it's off by about 11 flight cycles. Published LSTM results on FD001 are
roughly 13 to 16 RMSE, so this is in the expected range. Training takes about a minute
on a laptop CPU, with no GPU.

**Say it in the interview:** "I report RMSE because it's the benchmark standard, MAE
because it's easy for maintainers to read, and NASA's asymmetric score because in
aviation a late prediction is a safety problem while an early one is only a cost."

---

## Step 10. Track experiments with MLflow (MLOps, C.5.11.3)

**What we do**

Every training run logs to MLflow: the settings used (parameters), the results
(metrics, including the error after each LSTM epoch), and the saved model file.

```bash
make mlflow      # then open http://localhost:5000
```

**Why**
- After 20 experiments, nobody remembers which settings produced which score. MLflow
  is the lab notebook.
- Any model in production can be traced back to the exact run, data and code that
  produced it (the model card also stores the git commit). That traceability matters in
  a DoD environment.

**Say it in the interview:** "Every run is tracked in MLflow with parameters, metrics
and the model artifact, so any deployed model can be traced to the exact experiment
and commit that produced it."

---

## Step 11. Quality gate (MLOps)

**What we do**

```bash
make evaluate
```

Fails (exit code 1) if the selected model's test RMSE is above the limit in the config
(22 cycles).

**Why**
It's the ML version of a failing unit test in your Jenkins pipelines: a worse model
can never be deployed automatically. This is a place where your DevSecOps background
maps directly onto MLOps.

---

## Step 12. Serve the model as an API in Docker (deploy, C.5.11.3)

**What we do** (`api/app.py`, `Dockerfile`)

```bash
make serve                 # local, open http://localhost:8000/docs
make docker-build docker-run
```

Endpoints:
- `GET /health`: is the service up.
- `GET /model`: which model is loaded, which sensors it needs, its metrics.
- `POST /predict`: send one engine's recent cycles, get back RUL + status (OK / WARNING / CRITICAL).
- `POST /fleet`: send many engines, get back a priority-ranked list + readiness %.

**Why**
- A model sitting in a notebook helps nobody. An API lets any system (a maintenance
  app, a dashboard, another service) ask for predictions.
- **FastAPI** checks every request against a schema and rejects bad input with a clear
  error (HTTP 422), and auto-generates documentation at `/docs`.
- The model loads **once** at startup, not per request, so responses are fast.
- **Docker**: the same image runs on a laptop, in CI, or on EKS/ECS. Non-root user,
  slim base image and CPU-only PyTorch keep it small and hardened, the same habits as
  your STIG work.

**Say it in the interview:** "I packaged the model behind a FastAPI service with input
validation, containerized it with a hardened, non-root, CPU-only image, and the CI
pipeline smoke-tests the container before it's considered deployable."

---

## Step 13. CI/CD pipeline in GitHub Actions (MLOps, C.5.11.3)

**What we do** (`.github/workflows/ml-pipeline.yml`)

On every push or pull request, and on demand:

1. install → 2. unit tests → 3. download data (cached) + SQL → 4. train both models →
5. quality gate → 6. fleet ranking + drift report → 7. API tests → 8. build Docker image
and hit `/health` → 9. upload the model, metrics and MLflow runs as build artifacts.

**Why**
- Retraining becomes one button (`workflow_dispatch`), not a manual process on
  someone's laptop.
- Nothing reaches the "deployable" stage unless tests pass and the model clears the gate.
- Unit tests use small **synthetic** data, so they run in seconds with no download.

**Say it in the interview:** "Training, evaluation and packaging run in one GitHub
Actions pipeline with a quality gate. I'd add a manual approval and a push to ECR for
the production version, which is the same pattern I've used in my DevSecOps pipelines."

---

## Step 14. Monitor for drift (model monitoring gap, C.5.11.3)

**What we do** (`src/apm/monitor.py`)

```bash
make monitor       # current data vs training data
make drift-demo    # same, with a simulated faulty sensor -> ALERT
```

For each sensor we compare the **live** distribution with the **training** distribution:
- **PSI (Population Stability Index)**: split the training values into 10 bins, then
  measure how much the share of live data in each bin has moved.
  Under 0.1 = stable, 0.1 to 0.25 = watch it, over 0.25 = alert (investigate or retrain).
- **KS test**: a statistical test of whether two samples come from the same distribution.
- **Performance**: when the true RUL becomes known (after the engine is actually
  removed), compute RMSE again and compare it to the quality gate.

The demo adds a calibration bias to sensor s11 to show what an alert looks like.

**A design choice worth explaining:** we only compare each engine's **first 30 cycles**.
Wear itself changes the sensor readings. Our in-service engines are mostly younger than
the training engines (which ran all the way to failure), so comparing *all* cycles
flags every sensor as drifted, even though nothing is wrong. That's exactly what
happened on the first try: everything showed ALERT. Comparing engines at the same life
stage removes the wear effect, so a remaining shift points to sensors or environment.
Result: normal data → **OK** (all PSI under 0.05); simulated s11 fault → **ALERT** (PSI ≈ 3).

**Why**
- A model doesn't crash when the world changes. It quietly gets worse. New sensor
  firmware, a mis-calibrated sensor, or aircraft flying in a new environment (desert
  vs coastal) all shift the data away from what the model learned.
- Drift checks don't need the true answer, so they warn you weeks or months before
  accuracy metrics can.

**Say it in the interview:** "I monitor input drift per sensor with PSI and KS tests
against the training reference, and track RMSE once ground truth arrives. Drift is the
early warning; a performance drop past the gate triggers retraining."

---

## Step 15. Decision support: fleet readiness (C.5.11.4)

**What we do** (`src/apm/fleet.py`, `dashboard/app.py`)

```bash
make fleet         # ranked list -> artifacts/fleet_status.csv
make dashboard     # open http://localhost:8501
```

- Predict RUL for every in-service engine (the NASA test engines play this role).
- **CRITICAL**: 20 cycles or fewer left → ground and schedule maintenance now.
- **WARNING**: 50 or fewer → plan maintenance, pre-order parts.
- **OK**: no action.
- Rank by risk and compute **readiness %** (share of engines not critical).

The dashboard shows the readiness number, the priority list, sensor trends for any
engine, and the model's health and drift status.

**Why**
- Maintainers and commanders don't act on "RUL = 37.4". They act on "these 6 engines
  need attention this week, and readiness is 94%".
- Thresholds live in the config, so a maintenance officer can tune them to their parts
  lead time without touching the model.

**Say it in the interview:** "I turned predictions into a ranked maintenance list with
action thresholds and a fleet readiness percentage, because the value of predictive
maintenance comes from the decisions it supports, not the raw number."

---

## Step 16. Tests

```bash
make test
```

Tests cover: RUL labeling, data-quality checks, no engine overlap between train and
validation, feature shapes, SQL matching pandas, the NASA score's asymmetry, the LSTM
actually learning, fleet ranking order, drift detection catching an injected fault,
and the API (valid request, bad request → 422).

---

## Run everything

```bash
make setup
make all          # db -> train -> evaluate -> fleet -> monitor -> test
make serve        # API
make dashboard    # dashboard
make mlflow       # experiment tracking UI
```

---

## Glossary

| term | plain meaning |
|---|---|
| **Model** | a function learned from data: sensors in, predicted RUL out |
| **Training** | showing the model many examples with known answers so it adjusts itself to make smaller errors |
| **Feature** | an input column the model uses (a sensor reading, a rolling average) |
| **Label / target** | the answer we want to predict (here, RUL) |
| **Regression** | predicting a number (RUL) rather than a category |
| **Overfitting** | the model memorizes the training data, including its noise, and does badly on new data |
| **Data leakage** | information from validation/test data sneaks into training, so scores look better than reality |
| **Validation set** | data held back to compare models and tune settings |
| **Test set** | data held back until the very end for the final honest score |
| **Hyperparameter** | a setting we choose before training (learning rate, layers, window size) |
| **Epoch** | one full pass through the training data |
| **Batch** | a small group of samples the model learns from at once |
| **Loss** | the number the model tries to make smaller during training (here MSE) |
| **Learning rate** | how big a step the model takes when correcting itself |
| **Neural network** | layers of simple math units whose weights are learned from data |
| **LSTM** | a neural network for sequences that keeps a memory of earlier steps |
| **Dropout** | randomly switching off neurons during training to reduce overfitting |
| **Early stopping** | stop training when validation error stops improving |
| **Gradient boosting** | many small decision trees, each fixing the previous ones' mistakes |
| **Standardization** | rescaling each feature to mean 0, standard deviation 1 |
| **RMSE / MAE** | average size of the prediction error (RMSE punishes big errors more) |
| **Drift** | live data no longer looks like the training data |
| **PSI** | a number measuring how far a feature's distribution has shifted |
| **MLOps** | DevOps for ML: automated, tested, tracked, monitored training and deployment |
| **Inference** | using a trained model to make predictions |

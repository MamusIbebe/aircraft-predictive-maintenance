# Interview prep: Intermediate AI Engineer (ALD, predictive maintenance)

How to use this: read [PROCEDURE.md](PROCEDURE.md) once end to end, run `make all`
yourself, then practice saying the answers below **out loud** in your own words. You
don't need to memorize them. You need to understand the "why" well enough to explain it
differently if they ask from a different angle.

---

## 1. Your 60-second project pitch

> "To build hands-on ML experience for predictive maintenance, I built an end-to-end
> remaining-useful-life system on NASA's C-MAPSS turbofan engine dataset. On the data
> side I validated and labeled the data, loaded it into DuckDB for SQL analysis, and
> engineered rolling-window features. For modeling I started with a gradient-boosting
> baseline and then built an LSTM in PyTorch, using engine-level splits to avoid leakage
> and early stopping against overfitting. The selected model is off by about
> 11 cycles on average on NASA's 100 test engines (RMSE 14.6).
> Then I applied my DevSecOps background: MLflow tracks every run, a GitHub Actions
> pipeline trains, applies a quality gate and builds a hardened Docker image for a
> FastAPI prediction service, and a monitoring job checks for sensor drift with PSI.
> Finally I turned predictions into a fleet readiness view that ranks engines by risk,
> because the value is in the maintenance decisions, not the raw number."

---

## 2. Be honest about where you're coming from

They have your resume and know ML is newer to you. Own it, then show momentum:

> "My production background is cloud infrastructure and DevSecOps, which covers the
> deploy, secure and monitor half of this role. The gap was model development, so I
> built this project to close it. I'm strongest on the MLOps side and I've now done the
> full modeling loop myself. I know what I'd want to learn next: uncertainty estimates,
> handling multiple operating conditions, and working with real maintenance records."

Never claim production ML experience you don't have. "I built this in a project" is a
good answer. Being caught overstating is the main way to lose this interview.

---

## 3. Results to know by heart

| Model | Val RMSE | Test RMSE | Test MAE | NASA score |
|---|---|---|---|---|
| Gradient boosting (baseline) | 15.3 | 17.4 | 12.7 | 553 |
| **PyTorch LSTM (selected)** | **13.4** | **14.6** | **10.7** | **516** |

The LSTM wins on every metric and is selected because of its **validation** score.
On average it's off by about 11 flight cycles. Published LSTM results on FD001 are
roughly 13 to 16 RMSE, so this is in the expected range. Training takes about a minute
on a laptop CPU, with no GPU.

- **RMSE** ≈ typical error in cycles, big misses weighted more. Published LSTM results on
  FD001 are roughly 13 to 16; tuned simple models are typically 15 to 20.
- **NASA score**: lower is better; punishes late predictions more.
- Selected model is chosen on **validation**, then reported once on **test**.

---

## 4. Likely questions with model answers

### Data and features

**Q: Walk me through your data pipeline.**
Raw text → validate (nulls, duplicates, gaps in cycles) → label RUL → split by engine →
drop constant sensors → standardize with training statistics → rolling mean/std over
5, 10, 20 cycles (LSTM gets 30-cycle raw windows instead). Loaded into DuckDB for SQL
analysis; the rolling features also exist as SQL window functions, tested to match.

**Q: Why did you cap RUL at 125?**
Early in life there's no degradation signal, so the true RUL is unpredictable from the
sensors. Capping makes the target "healthy until wear starts, then counts down", which
is standard for C-MAPSS and focuses the model where maintenance decisions happen.

**Q: How did you avoid data leakage?**
Three ways: split by engine, not by row; fit the scaler on training engines only; choose
the model on validation and touch the test set once.

**Q: Which sensors did you drop and why?**
Seven sensors are constant in FD001 (s1, s5, s6, s10, s16, s18, s19): no information,
only noise. I dropped them automatically with a variance threshold rather than by hand,
so the same code works on other subsets.

**Q: What would change with real USMC data?**
Missing and irregular sensor data (impute or flag it, never silently drop), joining
sensor data to maintenance action records to get the labels, different aircraft types
and operating environments (normalize per condition), much less run-to-failure data
because parts are replaced early (censored data, survival analysis), and data
classification / access controls.

### Modeling

**Q: Why an LSTM? Why not just the tree model?**
The input is a time series. An LSTM reads the sequence in order and learns the trend
itself, where the tree model needs me to engineer rolling features. I trained both and
let the validation score decide. If they're close, the simpler model has the edge: it's
faster, cheaper and easier to explain to maintainers.

**Q: Explain how an LSTM works, simply.**
It reads one cycle at a time and carries a memory (the hidden and cell state) forward.
Gates decide what to keep, what to forget and what to output at each step. After the
30th cycle, the final hidden state summarizes the recent history, and a small dense
layer turns that into one number: predicted RUL.

**Q: How did you prevent overfitting?**
Early stopping on validation RMSE (keep the best epoch, stop after 6 with no
improvement), dropout 0.2, gradient clipping, a modest network size (64 units), and
engine-level validation so the check itself is honest.

**Q: What loss did you use and why?**
MSE, the standard for regression; it matches RMSE, the evaluation metric. A good
improvement would be an asymmetric loss that penalizes late predictions more, matching
the NASA score and the safety reality.

**Q: How would you tune it further?**
Search window length (20 to 50), hidden size, layers, learning rate, with Optuna or a
simple grid, logged to MLflow, always judged on validation. Also try a 1D-CNN or a small
Transformer, and an ensemble of the tree model and LSTM.

**Q: How confident is a prediction?**
Right now it's a single number, which is the main limitation. I'd add prediction
intervals with quantile regression or Monte Carlo dropout, so a planner sees
"30 cycles, likely 20 to 40" and plans with the lower bound.

### Metrics

**Q: Why RMSE and not accuracy?**
It's regression (predicting a number), not classification. RMSE and MAE are in cycles,
which planners understand. The NASA score adds the asymmetric safety cost.

**Q: When would you turn this into classification?**
If the decision is just "maintain within the next N cycles or not", a classifier on
"RUL < N" is simpler, and you'd report precision and recall. In aviation, recall on the
critical class matters most: missing an engine that's about to fail is the worst error.

### MLOps

**Q: Describe your ML pipeline.**
GitHub Actions: unit tests → data (cached) → train both models with MLflow tracking →
quality gate (fail if RMSE above threshold) → fleet ranking + drift report → API tests →
build Docker image and smoke-test `/health` → upload artifacts. Retraining is one click.

**Q: How do you monitor a model in production?**
Three layers: (1) service health: latency, errors, uptime, using Prometheus/CloudWatch
like any service; (2) data drift: PSI and KS test per sensor against the training data,
which warns early without needing labels; (3) performance: once the engine is actually
removed and the true RUL is known, compute RMSE and compare to the gate. Drift is the
early warning, a performance drop triggers retraining.

**Q: Your drift check compares only early cycles. Why?**
Degradation is itself a distribution shift. In-service engines are younger on average
than the run-to-failure training engines, so a naive comparison alerts on every sensor.
My first version did exactly that. Comparing engines at the same life stage (first 30
cycles) isolates sensor and environment changes from normal wear.

**Q: Why was training RMSE higher than validation RMSE?**
Dropout is active when training error is measured and off at evaluation, so the
training number is handicapped. It's not a sign of a problem by itself.

**Q: What is PSI?**
Bin the training values into deciles, measure the share of live data in each bin, and
sum (live% − train%) × ln(live% / train%). Under 0.1 stable, 0.1 to 0.25 watch, over 0.25
act. I demo it by simulating a sensor calibration bias, which turns the alert on.

**Q: How would you deploy this for real on AWS / in a DoD environment?**
Image to ECR with Trivy scanning, deploy to EKS via Argo CD (as in my DevSecOps
project), MLflow backed by RDS + S3, IAM roles per service, secrets in Vault or Secrets
Manager, STIG-hardened base images, the drift job on a schedule with CloudWatch alarms,
and a manual approval gate before promoting a new model. For a disconnected or IL5
environment, everything self-hosted, no external model APIs.

**Q: How do you version models?**
Every run in MLflow records parameters, metrics and the model file. The model card in
the artifact stores the git commit and timestamp. Next step: the MLflow Model Registry
with staging and production stages and a promotion step in the pipeline.

### Decision support and evaluating new techniques (C.5.11.4)

**Q: How does this help aircraft readiness?**
Predictions become a ranked list (CRITICAL ≤ 20 cycles, WARNING ≤ 50) with an action and
a readiness percentage. Maintenance can be scheduled before failure, parts ordered ahead,
and aircraft that would have gone down unexpectedly stay mission capable.
Thresholds are configurable to match parts lead times.

**Q: How would you evaluate a new technique, e.g. Transformers or an LLM?**
Same harness: same data split, same metrics, same quality gate, compared against the
current model in MLflow. Consider accuracy, plus cost, latency, explainability, and
whether it can run in our environment (on-prem, accredited). An LLM is a poor fit for
sensor regression, but useful for summarizing maintenance logs or free-text discrepancy
reports, which could become extra features.

---

## 5. Questions to ask them

- What maintenance data do you have today (sensor streams, NALCOMIS/maintenance records),
  and how much of it is labeled with actual failures or removals?
- Where would models run: on-prem, GovCloud, at the squadron level?
- How are model outputs used today: do maintainers see a dashboard, or does it feed a
  planning system?
- What does the current ML pipeline and monitoring look like?

---

## 6. Night-before checklist

- [ ] Run `make all` yourself and watch each step's output.
- [ ] Open MLflow (`make mlflow`) and be able to show the two runs and the LSTM's
      training curve.
- [ ] Open the API docs (`make serve` → `/docs`) and send one request.
- [ ] Run `make drift-demo` and explain why s11 alerts.
- [ ] Say the 60-second pitch out loud three times.
- [ ] Be able to draw the architecture diagram from the README on a whiteboard.

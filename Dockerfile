# --- Stage 1: the workshop. Installs the Python packages. ---
FROM registry.access.redhat.com/ubi9/ubi-stig:latest AS builder
USER 0
RUN dnf -y install --nodocs python3.12 python3.12-pip && dnf clean all
RUN python3.12 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
 && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && /opt/venv/bin/pip install --no-cache-dir pandas numpy scikit-learn joblib fastapi uvicorn setuptools==81.0.0 \
 && /opt/venv/bin/pip uninstall -y pip \
 && chmod -R a+rX /opt/venv

# --- Stage 2: the finished image. Contains only what the app needs. ---
FROM registry.access.redhat.com/ubi9/ubi-stig:latest
USER 0
RUN dnf -y upgrade --nodocs \
 && dnf -y install --nodocs --setopt=install_weak_deps=False python3.12 shadow-utils \
 && dnf clean all \
 && useradd --uid 1000 --create-home appuser

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY src/ src/
COPY models/feature_prep.joblib models/lstm.pt models/
COPY data/raw/test_FD001.txt data/raw/

ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 1000
EXPOSE 8000
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]

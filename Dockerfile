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

# STIG fixes
RUN find /home/appuser /root -maxdepth 1 -type f -name '.*' -exec chmod 600 {} +
RUN sed -i -E 's/^#[[:space:]]*(auth.*required.*pam_wheel.so.*use_uid)/\1/' /etc/pam.d/su \
 && grep '^auth.*required.*pam_wheel' /etc/pam.d/su
RUN sed -i -E 's/^([^#]*\bumask)[[:space:]]+[0-9]+/\1 077/' /etc/bashrc
RUN mkdir -p /etc/tmpfiles.d \
 && for f in bash_logout bash_profile bashrc cshrc tcshrc; do \
      echo "C /root/.$f 600 root root - /usr/share/rootfiles/.$f"; \
    done > /etc/tmpfiles.d/rootfiles.conf
RUN sed -i -e '/opensslcnf.config/d' \
      -e 's|^\[ *crypto_policy *\].*|&\n.include = /etc/crypto-policies/back-ends/opensslcnf.config|' \
      /etc/pki/tls/openssl.cnf \
 && grep 'include = .*opensslcnf.config' /etc/pki/tls/openssl.cnf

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

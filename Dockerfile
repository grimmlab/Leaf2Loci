# syntax=docker/dockerfile:1.6
# Leaf2Loci additive-only GWAS research environment, linux/amd64.
# Fetch permGWAS2 from its official GitHub repository at a required, immutable SHA.
# Do NOT silently substitute a recent commit for the historical manuscript version.
FROM --platform=linux/amd64 ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/workspace/Leaf2Loci/scripts:/workspace/Leaf2Loci/external/permGWAS:/opt/permGWAS

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git unzip gzip bash coreutils procps \
    libgomp1 libblas3 liblapack3 zlib1g \
    python3 python3-pip python-is-python3 \
    fonts-liberation \
 && rm -rf /var/lib/apt/lists/*

# Ubuntu 22.04 provides Python 3.10, as reported by the manuscript.
RUN python -c 'import sys; assert sys.version_info[:2] == (3,10), sys.version'

# PLINK 1.90b6.16, the Ubuntu archive release matching the manuscript.
ARG PLINK_DEB_VERSION="1.90~b6.16-200217-1"
ARG PLINK_DEB_URL="https://archive.ubuntu.com/ubuntu/pool/universe/p/plink1.9/plink1.9_1.90~b6.16-200217-1_amd64.deb"
RUN curl -fsSL "$PLINK_DEB_URL" -o /tmp/plink.deb \
 && dpkg -i /tmp/plink.deb \
 && test "$(dpkg-query -W -f='${Version}' plink1.9)" = "$PLINK_DEB_VERSION" \
 && rm /tmp/plink.deb \
 && ln -s /usr/bin/plink1.9 /usr/local/bin/plink \
 && plink1.9 --version | grep -F 'v1.90b6.16'

# GEMMA 0.98.5 prebuilt static release. MD5 matches upstream release notes.
ARG GEMMA_VERSION=0.98.5
RUN curl -fsSL "https://github.com/genetics-statistics/GEMMA/releases/download/v${GEMMA_VERSION}/gemma-${GEMMA_VERSION}-linux-static-AMD64.gz" -o /tmp/gemma.gz \
 && gunzip -c /tmp/gemma.gz > /usr/local/bin/gemma \
 && chmod 0755 /usr/local/bin/gemma \
 && echo 'f5e90535ff6a36867dcb5f6b0fb24135  /usr/local/bin/gemma' | md5sum -c - \
 && rm /tmp/gemma.gz

# PyTorch 1.11.0+cu113 is the manuscript backend. No CPU-equivalence claim.
RUN python -m pip install --no-cache-dir 'pip==24.0' \
 && python -m pip install --no-cache-dir \
    'torch==1.11.0+cu113' --extra-index-url https://download.pytorch.org/whl/cu113

# Provisional application-package versions, pinned for deterministic rebuilds;
# these are NOT verified to be the original historical package lock.
COPY docker/requirements-analysis.txt /tmp/requirements-analysis.txt
COPY docker/requirements-validated.lock /tmp/requirements-validated.lock
RUN python -m pip install --no-cache-dir -r /tmp/requirements-analysis.txt

# Fetch permGWAS2 directly at the version-controlled exact commit SHA.
# The lock file is included with Leaf2Loci; users need not clone permGWAS or
# export build variables. This official release SHA is NOT yet validated as the
# exact revision used for the manuscript.
COPY docker/permGWAS.commit /tmp/permGWAS.commit
ARG PERMGWAS_REPOSITORY=https://github.com/grimmlab/permGWAS.git
RUN expected_sha="$(tr -d '[:space:]' < /tmp/permGWAS.commit)" \
 && [[ "$expected_sha" =~ ^[0-9a-f]{40}$ ]] \
 && git clone "$PERMGWAS_REPOSITORY" /opt/permGWAS \
 && git -C /opt/permGWAS checkout --detach "$expected_sha" \
 && test "$(git -C /opt/permGWAS rev-parse HEAD)" = "$expected_sha" \
 && test -f /opt/permGWAS/permGWAS.py \
 && test -f /opt/permGWAS/Docker/requirements.txt \
 && mkdir -p /workspace/Leaf2Loci/external \
 && ln -s /opt/permGWAS /workspace/Leaf2Loci/external/permGWAS \
 && printf '%s\n' "$expected_sha" > /opt/permGWAS-commit.txt \
 && echo "Pinned permGWAS2 Git checkout: $expected_sha"

# Install exact vendored permGWAS dependency declarations. Fail closed if
# they conflict with the pinned manuscript PyTorch build.
RUN python -m pip install --no-cache-dir \
    -r /opt/permGWAS/Docker/requirements.txt \
 && python -m pip install --no-cache-dir -r /tmp/requirements-validated.lock \
 && python -m pip check \
 && python - <<'PY'
import sys, torch
assert sys.version_info[:2] == (3, 10)
# PyTorch 1.11 wraps __version__ in TorchVersion; comparing that object may
# import pkg_resources, which setuptools 84 (the validated pin) removed.
# Compare its plain string representation to preserve the historical package lock.
torch_version = str(torch.__version__)
assert torch_version == '1.11.0+cu113', torch_version
assert torch.version.cuda == '11.3', torch.version.cuda
assert torch.tensor([1.0]).add(2.0).item() == 3.0
print('PyTorch:', torch_version, 'CUDA backend:', torch.version.cuda)
PY

# Fail the build if any observed historical Python distribution has been replaced.
RUN python - <<'PYLOCK'
from importlib import metadata
from pathlib import Path
from packaging.utils import canonicalize_name

errors = []
for line in Path('/tmp/requirements-validated.lock').read_text().splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    name, expected = line.split('==', 1)
    try:
        actual = metadata.version(name)
    except metadata.PackageNotFoundError:
        errors.append(f'{name}: not installed; wanted {expected}')
        continue
    if actual != expected:
        errors.append(f'{name}: installed {actual}, wanted {expected}')
if errors:
    raise RuntimeError('Historical lock mismatch:\n' + '\n'.join(errors))
print('Validated Python package versions match observed historical freeze')
PYLOCK

# Only research program dependencies: no segmentation model/checkpoint here.
RUN python - <<'PY'
import numpy, pandas, scipy, matplotlib, h5py, yaml, openpyxl, requests, bs4, lxml
print('All Leaf2Loci Python imports available.')
PY

WORKDIR /workspace/Leaf2Loci
CMD ["bash"]

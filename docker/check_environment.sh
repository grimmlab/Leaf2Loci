#!/usr/bin/env bash
# Environment smoke test only 
set -euo pipefail
cd /workspace/Leaf2Loci
python --version
plink1.9 --version
gemma -h >/tmp/leaf2loci_gemma_help.txt 2>&1 || true
if ! grep -iq 'gemma' /tmp/leaf2loci_gemma_help.txt; then
  echo 'GEMMA did not return its expected help output' >&2
  exit 1
fi
python - <<'PY'
import torch, numpy, pandas, scipy, matplotlib, h5py, yaml, openpyxl, requests, bs4, lxml
# torch 1.11 uses a TorchVersion wrapper that imports pkg_resources for
# comparisons; setuptools 84 removes pkg_resources. Convert to plain str.
torch_version = str(torch.__version__)
assert torch_version == '1.11.0+cu113', torch_version
assert torch.version.cuda == '11.3', torch.version.cuda
assert torch.tensor([1.0]).add(2.0).item() == 3.0
print('PyTorch:', torch_version, 'compiled CUDA:', torch.version.cuda)
print('GPU visible:', torch.cuda.is_available())
print('All pipeline Python scientific imports succeeded')
PY
test -f external/permGWAS/permGWAS.py
test -L external/permGWAS
printf 'permGWAS source SHA: '
actual_sha="$(git -c safe.directory=/opt/permGWAS -C /opt/permGWAS rev-parse HEAD)"
printf '%s\n' "$actual_sha"
expected_sha="$(cat /opt/permGWAS-commit.txt)"
if [[ "$actual_sha" != "$expected_sha" ]]; then
  echo "permGWAS source SHA differs from the image build pin" >&2
  exit 1
fi
echo 'Environment smoke test passed.'

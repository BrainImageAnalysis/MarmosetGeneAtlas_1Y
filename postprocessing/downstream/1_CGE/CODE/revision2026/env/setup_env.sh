#!/usr/bin/env bash
# Builds the CGE revision environment on the LOCAL disk (not on the sshfs mount: ~1 GB of small files).
# Usage: bash setup_env.sh [venv_dir] [path_to_skibbe_dpw]
set -euo pipefail
V=${1:-$HOME/.venvs/shimogori-cge}
DPW=${2:-/home/username/projects_mnt/shimogori_adult/skibbe_dpw/dpw}   # server: /home/username/shimogori/shimogori_adult/skibbe_dpw/dpw
HERE=$(cd "$(dirname "$0")" && pwd)
uv venv "$V" --python 3.12
uv pip install --python "$V/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$V/bin/python" -r <(grep -v '^torch' "$HERE/requirements.txt")
# make the local `pw` library (skibbe_dpw) importable without sys.path.append
SP=$("$V/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$DPW" > "$SP/skibbe_dpw.pth"
"$V/bin/python" -m ipykernel install --user --name shimogori-cge --display-name "Python (shimogori-cge)"
"$V/bin/python" -c "import torch, sklearn, nibabel; from pw import tools; print('ok', torch.__version__, sklearn.__version__)"

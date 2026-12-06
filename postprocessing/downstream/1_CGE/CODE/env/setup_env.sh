#!/usr/bin/env bash
# Builds the CGE analysis environment on the LOCAL disk (not on the sshfs mount: ~1 GB of small files).
# Usage: bash setup_env.sh [venv_dir] [path_to_skibbe_dpw]
#   venv_dir             default ~/.venvs/shimogori-cge (the path used by run_all.sh and the other CGE scripts)
#   path_to_skibbe_dpw   folder that holds the `pw` package; default registration/skibbe_dpw/dpw of this repository
# Needs `uv`. Creates the venv (Python 3.12), installs torch from the CPU index and the other packages of
# requirements.txt, registers the Jupyter kernel "shimogori-cge" and ends with an import test.
set -euo pipefail
V=${1:-$HOME/.venvs/shimogori-cge}
HERE=$(cd "$(dirname "$0")" && pwd)
DPW=${2:-$(cd "$HERE/../../../../../registration/skibbe_dpw/dpw" && pwd)}   # default: the pw library in this repository
uv venv "$V" --python 3.12
uv pip install --python "$V/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$V/bin/python" -r <(grep -v '^torch' "$HERE/requirements.txt")
# make the local `pw` library (skibbe_dpw) importable without sys.path.append
SP=$("$V/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$DPW" > "$SP/skibbe_dpw.pth"
"$V/bin/python" -m ipykernel install --user --name shimogori-cge --display-name "Python (shimogori-cge)"
"$V/bin/python" -c "import torch, sklearn, nibabel; from pw import tools; print('ok', torch.__version__, sklearn.__version__)"

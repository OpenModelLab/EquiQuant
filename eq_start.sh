#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"


site=$(python -c "import site; print(site.getsitepackages()[0])")
echo "Installed packages are in ${site}."
cp -rf modelopt modelopt_recipes msmodelslim "${site}"/

yaml_path="${1:-config/configs/Qwen3.5-35B-A3B.yaml}"
if [ ! -f "${yaml_path}" ]; then echo "Config not found: ${yaml_path}"; exit 1; fi
echo "============================================Begin EQ===================================================="
export YAML_PATH="${yaml_path}"
python main.py


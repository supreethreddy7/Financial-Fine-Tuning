
#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main_predict_msft_eth_api.py --outdir outputs

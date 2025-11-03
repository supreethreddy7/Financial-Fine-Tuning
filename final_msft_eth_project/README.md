
# Final MSFT Next-Day Price Prediction (USD & ETH via API)

This project uses **local (synthetic) Microsoft insider-like data** for both training and testing,
and fetches **live ETH-USD rate** from **CoinGecko** to convert predicted next-day stock prices to ETH.
It trains **all models** (Decision Tree, Random Forest, SVM linear/poly/**RBF**, KMeans, SVR RBF, RF Regr)
with **RFE** feature selection and **overwrites outputs** each run.

## Run (macOS / VS Code)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/main_predict_msft_eth_api.py --outdir outputs
```

## Outputs (overwritten each run)
- `outputs/results_classification.csv`
- `outputs/results_regression.csv`
- `outputs/predictions.csv`  ← includes live ETH conversion (falls back if offline)

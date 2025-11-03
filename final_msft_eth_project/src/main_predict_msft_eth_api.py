
#!/usr/bin/env python3
import argparse, json, time, requests
from pathlib import Path
import numpy as np, pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import RFE
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, ClassifierMixin

def add_time_features(df, date_col="transactionDate"):
    d = pd.to_datetime(df[date_col], errors="coerce")
    out = df.copy()
    out["Year"] = d.dt.year.astype("Int64")
    out["Month"] = d.dt.month.astype("Int64")
    out["DayOfWeek"] = d.dt.dayofweek.astype("Int64")
    out["TxnTimestamp"] = (d.view("int64") // 10**9).astype("Int64")
    return out

class KMeansClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_clusters=2, random_state=42):
        self.n_clusters = n_clusters; self.random_state = random_state
    def fit(self, X, y):
        self.km_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        self.km_.fit(X)
        self.map_ = {}
        for k in range(self.n_clusters):
            idx = np.where(self.km_.labels_==k)[0]
            self.map_[k] = int(np.round(np.mean(y[idx]))) if len(idx)>0 else 0
        return self
    def predict(self, X):
        cl = self.km_.predict(X)
        return np.array([self.map_.get(c,0) for c in cl])

def build_preprocessor(features, cat_cols):
    num_cols = [c for c in features if c not in cat_cols]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])

def rfe_top4(tr, target_col, reg=False):
    tmp = tr.copy()
    tmp["TypeBin"] = (tmp["Type"]=="Buy").astype(int)
    feats = ["Shares","Price","DollarVolume","Year","Month","DayOfWeek","TxnTimestamp","TypeBin"]
    y = tr[target_col].astype(float if reg else int).values
    base = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1) if reg \
           else RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)
    rfe = RFE(estimator=base, n_features_to_select=4, step=1)
    rfe.fit(tmp[feats].values, y)
    sel_proxy = [f for f, m in zip(feats, rfe.support_) if m]
    final_feats = [("Type" if f=="TypeBin" else f) for f in sel_proxy]
    return final_feats, sel_proxy

def get_eth_usd_rate(timeout=10, fallback=3000.0):
    url = "https://api.coingecko.com/api/v3/simple/price"
    try:
        r = requests.get(url, params={"ids":"ethereum","vs_currencies":"usd"}, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return float(data["ethereum"]["usd"])
    except Exception as e:
        print(f"[WARN] CoinGecko fetch failed, fallback={fallback}. Reason: {e}")
        return float(fallback)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(args.train); te = pd.read_csv(args.test)

    # Feature engineering
    keep_cls = ["Shares","Price","DollarVolume","Type","transactionDate","TargetUpNextDay"]
    keep_reg = ["Shares","Price","DollarVolume","Type","transactionDate","NextDayPrice"]
    trc = add_time_features(tr[keep_cls].copy())
    tec = add_time_features(te[keep_cls].copy())
    trr = add_time_features(tr[keep_reg].copy())
    ter = add_time_features(te[keep_reg].copy())

    # Classification
    f_cls, proxy_cls = rfe_top4(trc, "TargetUpNextDay", reg=False)
    cat_cls = [c for c in ["Type"] if c in f_cls]
    pre_cls = build_preprocessor(f_cls, cat_cols=cat_cls)
    Xtrc, ytrc = trc[f_cls], trc["TargetUpNextDay"].astype(int).values
    Xtec, ytec = tec[f_cls], tec["TargetUpNextDay"].astype(int).values

    models_cls = [
        ("Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=450, random_state=42, n_jobs=-1)),
        ("SVM Linear", SVC(kernel="linear", random_state=42)),
        ("SVM Polynomial", SVC(kernel="poly", degree=3, coef0=1, random_state=42)),
        ("SVM RBF", SVC(kernel="rbf", gamma="scale", random_state=42)),
        ("K-Means Clustering", KMeansClassifier(n_clusters=2, random_state=42)),
    ]
    rec_cls = []
    for name, model in models_cls:
        pipe = Pipeline([("pre", pre_cls), ("model", model)])
        t0 = time.perf_counter()
        pipe.fit(Xtrc, ytrc)
        pred = pipe.predict(Xtec)
        elapsed = time.perf_counter() - t0
        acc = accuracy_score(ytec, pred)*100.0
        rec_cls.append({"ML Algorithm": name, "Prediction Accuracy": round(acc,2), "Time (s)": round(elapsed,2)})
    pd.DataFrame(rec_cls).sort_values(["Prediction Accuracy","Time (s)"], ascending=[False, True]).to_csv(out/"results_classification.csv", index=False)

    # Regression
    f_reg, proxy_reg = rfe_top4(trr, "NextDayPrice", reg=True)
    cat_reg = [c for c in ["Type"] if c in f_reg]
    pre_reg = build_preprocessor(f_reg, cat_cols=cat_reg)
    Xtrr, ytrr = trr[f_reg], trr["NextDayPrice"].astype(float).values
    Xter, yter = ter[f_reg], ter["NextDayPrice"].astype(float).values

    models_reg = [
        ("SVR RBF", SVR(kernel="rbf", gamma="scale")),
        ("Random Forest Regr", RandomForestRegressor(n_estimators=550, random_state=42, n_jobs=-1)),
    ]
    rec_reg = []
    best_model = None
    best_mae = float("inf")
    for name, model in models_reg:
        pipe = Pipeline([("pre", pre_reg), ("model", model)])
        t0 = time.perf_counter()
        pipe.fit(Xtrr, ytrr)
        pred = pipe.predict(Xter)
        elapsed = time.perf_counter() - t0
        mae = mean_absolute_error(yter, pred)
        r2  = r2_score(yter, pred)
        rec_reg.append({"Regressor": name, "MAE": round(mae,3), "R2": round(float(r2),3), "Time (s)": round(elapsed,2)})
        if mae < best_mae:
            best_mae = mae; best_model = pipe

    pd.DataFrame(rec_reg).sort_values(["MAE","Time (s)"], ascending=[True, True]).to_csv(out/"results_regression.csv", index=False)

    # ETH conversion via live API (with fallback)
    eth_usd = get_eth_usd_rate()
    pred_usd = best_model.predict(Xter)
    pred_eth = pred_usd / eth_usd
    preds = pd.DataFrame({
        "transactionDate": te["transactionDate"].values,
        "Price_Today_USD": te["Price"].values,
        "PredictedPriceUSD_NextDay": np.round(pred_usd, 2),
        "ETH_USD_Rate": np.full_like(pred_usd, eth_usd, dtype=float),
        "PredictedPriceETH_NextDay": np.round(pred_eth, 6),
        "ActualNextDayPriceUSD": te["NextDayPrice"].values
    })
    preds.to_csv(out/"predictions.csv", index=False)

    with open(out/"rfe_selected_features.json","w") as f:
        json.dump({"classification_selected": f_cls, "classification_proxy": proxy_cls,
                   "regression_selected": f_reg, "regression_proxy": proxy_reg}, f, indent=2)

if __name__ == "__main__":
    main()

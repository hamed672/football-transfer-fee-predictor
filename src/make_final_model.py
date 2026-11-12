import json
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

df = pd.read_parquet("data/model_data.parquet")
df["transfer_date"] = pd.to_datetime(df["transfer_date"])
df = df.sort_values("transfer_date").reset_index(drop=True)

with open("data/feature_sets.json", encoding="utf-8") as f:
    fs = json.load(f)
CAT = fs["categorical"]
COLS = fs["A_with_mv"]

ref = joblib.load("models/A_with_mv__direct__lgbm.joblib")
params = ref["model"].get_params()            # hyperparametres retenus en Phase 5
N_SEEDS = 5
lines = []


def out(t=""):
    lines.append(str(t))


cats = {c: sorted(df[c].astype(str).unique()) for c in COLS if c in CAT}


def make_X(d):
    X = d[COLS].copy()
    for c in COLS:
        if c in CAT:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


def fit_predict(train, test, seeds=3):
    Xtr, Xte = make_X(train), make_X(test)
    preds = []
    for s in range(seeds):
        p = dict(params)
        p["random_state"] = s
        m = lgb.LGBMRegressor(**p).fit(Xtr, train["y"].to_numpy())
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)


# ---------- 1. Erreurs hors echantillon, validation glissante ----------
edges = list(pd.date_range("2020-07-01", df["transfer_date"].max(), freq="6MS"))
edges.append(df["transfer_date"].max() + pd.Timedelta(days=1))
parts = []
for lo, hi in zip(edges[:-1], edges[1:]):
    tr = df[df["transfer_date"] < lo]
    te = df[(df["transfer_date"] >= lo) & (df["transfer_date"] < hi)]
    if len(te) == 0 or len(tr) < 600:
        continue
    o = te[["transfer_id", "transfer_date", "fee", "mv", "y"]].copy()
    o["pred_log"] = fit_predict(tr, te)
    parts.append(o)
    print(f"fold {lo.date()} -> {hi.date()} : train={len(tr)} test={len(te)}")
oof = pd.concat(parts, ignore_index=True)
oof["pred_fee"] = np.expm1(oof["pred_log"]).clip(lower=0)
oof["r"] = oof["y"] - oof["pred_log"]            # > 0 : le fee depasse la prediction
oof["r_b1"] = oof["y"] - np.log1p(oof["mv"])
oof["year"] = oof["transfer_date"].dt.year
oof.to_parquet("data/oof_predictions.parquet", index=False)

out("=== ERREURS HORS ECHANTILLON (validation glissante, par annee) ===")
g = oof.groupby("year")
rep = pd.DataFrame({"n": g.size(),
                    "RMSE_modele": g["r"].apply(lambda x: np.sqrt((x ** 2).mean())),
                    "RMSE_B1": g["r_b1"].apply(lambda x: np.sqrt((x ** 2).mean()))})
rep["gain_%"] = (rep["RMSE_modele"] / rep["RMSE_B1"] - 1) * 100
out(rep.round(3).to_string())
out(f"TOTAL n={len(oof)} : RMSE modele={np.sqrt((oof['r'] ** 2).mean()):.3f}"
    f"  RMSE B1={np.sqrt((oof['r_b1'] ** 2).mean()):.3f}")

# ---------- 2. Intervalles par tranche de valeur predite ----------
EDGES = [0, 5e6, 15e6, np.inf]
LABELS = ["<5M", "5-15M", "15M+"]
QS = {"q05": .05, "q10": .10, "q50": .50, "q90": .90, "q95": .95}
oof["band"] = pd.cut(oof["pred_fee"], EDGES, labels=LABELS, right=False)


def quantiles(d):
    res = {}
    for lab in LABELS:
        r = d.loc[d["band"] == lab, "r"]
        res[lab] = {k: float(r.quantile(v)) for k, v in QS.items()}
        res[lab]["n"] = int(len(r))
    return res


# controle honnete : calibration avant 2024-07, verification apres
cut = pd.Timestamp("2024-07-01")
cal, tst = oof[oof["transfer_date"] < cut], oof[oof["transfer_date"] >= cut]
q_cal = quantiles(cal)
glob = {k: float(cal["r"].quantile(v)) for k, v in QS.items()}

out("\n=== COUVERTURE DES INTERVALLES SUR LA PERIODE DE TEST (calibres avant 2024-07) ===")
out(f"calibration : n={len(cal)} ; verification : n={len(tst)}")
rows = []
for lab in LABELS:
    t = tst[tst["band"] == lab]
    row = {"tranche": lab, "n_test": len(t), "n_calib": q_cal[lab]["n"]}
    for level, lo, hi in (("80%", "q10", "q90"), ("90%", "q05", "q95")):
        row[f"par_tranche_{level}"] = ((t["r"] >= q_cal[lab][lo]) & (t["r"] <= q_cal[lab][hi])).mean()
        row[f"constant_{level}"] = ((t["r"] >= glob[lo]) & (t["r"] <= glob[hi])).mean()
    rows.append(row)
out(pd.DataFrame(rows).round(3).to_string(index=False))
for level, lo, hi in (("80%", "q10", "q90"), ("90%", "q05", "q95")):
    ins = np.zeros(len(tst), dtype=bool)
    for lab in LABELS:
        m = (tst["band"] == lab).to_numpy()
        ins[m] = ((tst.loc[m, "r"] >= q_cal[lab][lo]) & (tst.loc[m, "r"] <= q_cal[lab][hi])).to_numpy()
    out(f"Couverture globale {level} (par tranche) : {ins.mean():.3f}")

out("\n=== BIAIS SUR LA PERIODE DE TEST (log, pred - reel ; > 0 = surestimation) ===")
out(f"moyenne : {(-tst['r']).mean():+.3f}   mediane : {(-tst['r']).median():+.3f}")

q_all = quantiles(oof)
out("\n=== QUANTILES FINAUX (toutes donnees hors echantillon) ===")
out(pd.DataFrame(q_all).T.round(3).to_string())
out("\nExemples d'intervalle 80% :")
for pred in (3e6, 10e6, 30e6, 60e6):
    lab = LABELS[0] if pred < 5e6 else LABELS[1] if pred < 15e6 else LABELS[2]
    q = q_all[lab]
    out("  prediction %4.0fM (%s) -> [%.1fM ; %.1fM]" % (
        pred / 1e6, lab,
        np.expm1(np.log1p(pred) + q["q10"]) / 1e6,
        np.expm1(np.log1p(pred) + q["q90"]) / 1e6))

# ---------- 3. Modele final : toutes les donnees ----------
Xall = make_X(df)
models = []
for s in range(N_SEEDS):
    p = dict(params)
    p["random_state"] = s
    models.append(lgb.LGBMRegressor(**p).fit(Xall, df["y"].to_numpy()))
bundle = {
    "models": models, "cols": COLS, "cats": cats,
    "cat_cols": [c for c in COLS if c in CAT],
    "bands": {"labels": LABELS, "upper_edges": [5e6, 15e6]},
    "quantiles": q_all,
    "info": {"n_train": int(len(df)),
             "date_min": str(df["transfer_date"].min().date()),
             "date_max": str(df["transfer_date"].max().date()),
             "n_seeds": N_SEEDS},
}
joblib.dump(bundle, "models/final_model.joblib")
with open("models/interval_quantiles_by_band.json", "w", encoding="utf-8") as f:
    json.dump(q_all, f, indent=2)

chk = np.sqrt(np.mean((df["y"].to_numpy() - np.mean([m.predict(Xall) for m in models], axis=0)) ** 2))
out(f"\nModele final entraine sur {len(df)} transferts ({bundle['info']['date_min']} -> {bundle['info']['date_max']}).")
out(f"Controle de coherence uniquement (RMSE_log sur les donnees d'entrainement, optimiste) : {chk:.3f}")
out("Fichier : models/final_model.joblib")

with open("make_final_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Termine : resultats dans make_final_output.txt")
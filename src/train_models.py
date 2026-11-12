import json
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42

df = pd.read_parquet("data/model_data.parquet")
with open("data/feature_sets.json", encoding="utf-8") as f:
    fs = json.load(f)
CAT = fs["categorical"]
SETS = {"A_with_mv": fs["A_with_mv"], "B_without_mv": fs["B_without_mv"]}

tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "valid"].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
trva = pd.concat([tr, va], ignore_index=True)

lines = []


def out(t=""):
    lines.append(str(t))


# ---------- Cible, conversion, metriques ----------
def target(d, mode):
    y = d["y"].to_numpy()
    if mode == "residual":                      # ecart entre log(fee) et log(valeur)
        return y - np.log(d["mv"].to_numpy())
    return y


def to_fee(yhat, d, mode):
    base = np.log(d["mv"].to_numpy()) if mode == "residual" else 0.0
    return np.clip(np.expm1(np.asarray(yhat) + base), 0, None)


def rmse_log(fee_true, fee_pred):
    return float(np.sqrt(np.mean((np.log1p(fee_true) - np.log1p(fee_pred)) ** 2)))


def metrics(fee_true, fee_pred):
    yt, yp = np.log1p(fee_true), np.log1p(fee_pred)
    return {
        "MAE_Meur": float(np.abs(fee_true - fee_pred).mean() / 1e6),
        "RMSE_log": rmse_log(fee_true, fee_pred),
        "R2_log": float(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()),
        "MedAPE_%": float(np.median(np.abs(fee_true - fee_pred) / fee_true) * 100),
    }


# ---------- Pretraitement pour Ridge et Random Forest ----------
def make_prep(cols):
    num = [c for c in cols if c not in CAT]
    cat = [c for c in cols if c in CAT]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                              sparse_output=False), cat),
    ])


def run_ridge(cols, mode):
    m = Pipeline([("prep", make_prep(cols)),
                  ("model", RidgeCV(alphas=np.logspace(-2, 3, 30)))])
    m.fit(tr[cols], target(tr, mode))
    p_val = to_fee(m.predict(va[cols]), va, mode)
    m_final = clone(m).fit(trva[cols], target(trva, mode))
    p_te = to_fee(m_final.predict(te[cols]), te, mode)
    info = f"alpha={m_final.named_steps['model'].alpha_:.3f}"
    return p_val, p_te, {"model": m_final, "cols": cols, "mode": mode}, info


def build_rf(cols, msl, mf):
    return Pipeline([("prep", make_prep(cols)),
                     ("model", RandomForestRegressor(
                         n_estimators=400, min_samples_leaf=msl, max_features=mf,
                         n_jobs=-1, random_state=SEED))])


def run_rf(cols, mode):
    best = None
    for msl in (2, 5):
        for mf in (0.33, 0.6):
            m = build_rf(cols, msl, mf).fit(tr[cols], target(tr, mode))
            p = to_fee(m.predict(va[cols]), va, mode)
            score = rmse_log(va["fee"].to_numpy(), p)
            if best is None or score < best[0]:
                best = (score, msl, mf, p)
    _, msl, mf, p_val = best
    m_final = build_rf(cols, msl, mf).fit(trva[cols], target(trva, mode))
    p_te = to_fee(m_final.predict(te[cols]), te, mode)
    info = f"min_samples_leaf={msl}, max_features={mf}"
    return p_val, p_te, {"model": m_final, "cols": cols, "mode": mode}, info


# ---------- LightGBM ----------
def to_lgb(d, cols, cats):
    X = d[cols].copy()
    for c in cols:
        if c in CAT:
            X[c] = pd.Categorical(X[c], categories=cats[c])
    return X


def lgbm_params(nl, mcs):
    return dict(learning_rate=0.03, num_leaves=nl, min_child_samples=mcs,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_lambda=1.0, random_state=SEED, verbose=-1)


def run_lgbm(cols, mode):
    cats = {c: sorted(tr[c].unique()) for c in cols if c in CAT}
    Xtr, Xva = to_lgb(tr, cols, cats), to_lgb(va, cols, cats)
    best = None
    for nl in (4, 8, 16):
        for mcs in (15, 30):
            m = lgb.LGBMRegressor(n_estimators=2000, **lgbm_params(nl, mcs))
            m.fit(Xtr, target(tr, mode),
                  eval_set=[(Xva, target(va, mode))],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            p = to_fee(m.predict(Xva), va, mode)
            score = rmse_log(va["fee"].to_numpy(), p)
            if best is None or score < best["score"]:
                best = {"score": score, "nl": nl, "mcs": mcs,
                        "iters": int(m.best_iteration_), "p_val": p}
    cats_f = {c: sorted(trva[c].unique()) for c in cols if c in CAT}
    n_final = max(50, int(best["iters"] * 1.2))
    m_final = lgb.LGBMRegressor(n_estimators=n_final, **lgbm_params(best["nl"], best["mcs"]))
    m_final.fit(to_lgb(trva, cols, cats_f), target(trva, mode))
    p_te = to_fee(m_final.predict(to_lgb(te, cols, cats_f)), te, mode)
    info = f"num_leaves={best['nl']}, min_child_samples={best['mcs']}, n_estimators={n_final}"
    bundle = {"model": m_final, "cols": cols, "mode": mode, "cats": cats_f}
    return best["p_val"], p_te, bundle, info


# ---------- Baselines ----------
rows, info_rows, preds_val, preds_te = [], [], {}, {}
ratio_train = (tr["fee"] / tr["mv"]).median()
for split, d in (("valid", va), ("test", te)):
    for name, pred in (("B1 fee = valeur marchande", d["mv"].to_numpy()),
                       ("B2 fee = valeur x ratio train", d["mv"].to_numpy() * ratio_train)):
        rows.append({"split": split, "feature_set": "-", "target": "-",
                     "model": name, **metrics(d["fee"].to_numpy(), pred)})

# ---------- Entrainement ----------
RUNNERS = {"ridge": run_ridge, "rf": run_rf, "lgbm": run_lgbm}
for set_name, cols in SETS.items():
    modes = ["direct"] if set_name == "B_without_mv" else ["direct", "residual"]
    for mode in modes:
        for mname, runner in RUNNERS.items():
            p_val, p_te, bundle, info = runner(cols, mode)
            key = f"{set_name}__{mode}__{mname}"
            preds_val[key], preds_te[key] = p_val, p_te
            for split, d, p in (("valid", va, p_val), ("test", te, p_te)):
                rows.append({"split": split, "feature_set": set_name, "target": mode,
                             "model": mname, **metrics(d["fee"].to_numpy(), p)})
            info_rows.append(f"{key}: {info}")
            joblib.dump(bundle, f"models/{key}.joblib")
            print("OK", key)

# ---------- Rapport ----------
res = pd.DataFrame(rows)
for split in ("valid", "test"):
    m = res["split"] == split
    b1 = res[m & res["model"].str.startswith("B1")].iloc[0]
    res.loc[m, "dMAE_%"] = (res.loc[m, "MAE_Meur"] / b1["MAE_Meur"] - 1) * 100
    res.loc[m, "dRMSE_%"] = (res.loc[m, "RMSE_log"] / b1["RMSE_log"] - 1) * 100

out("Lecture : dMAE_% et dRMSE_% = ecart relatif vs B1 (negatif = meilleur que B1).")
out("Les scores VALID sont legerement optimistes (hyperparametres choisis dessus) ;")
out("seul le TEST fait foi. Ne retouche pas les modeles d'apres le test.")
for split in ("valid", "test"):
    out(f"\n=== {split.upper()} (tri par RMSE_log) ===")
    out(res[res["split"] == split].drop(columns="split")
        .sort_values("RMSE_log").round(3).to_string(index=False))

out("\n=== HYPERPARAMETRES RETENUS ===")
out("\n".join(info_rows))

# ---------- Sauvegarde des predictions (pour la Phase 6) ----------
for name, d, store in (("valid", va, preds_val), ("test", te, preds_te)):
    o = d.copy()
    o["pred__B1"] = d["mv"].to_numpy()
    for k, v in store.items():
        o[f"pred__{k}"] = v
    o.to_parquet(f"data/predictions_{name}.parquet", index=False)

with open("train_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Termine : resultats dans train_output.txt")
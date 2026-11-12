import json
import os
import warnings

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")
os.makedirs("reports", exist_ok=True)

te = pd.read_parquet("data/predictions_test.parquet")
va = pd.read_parquet("data/predictions_valid.parquet")
mdata = pd.read_parquet("data/model_data.parquet")
with open("data/feature_sets.json", encoding="utf-8") as f:
    CAT = json.load(f)["categorical"]

PRIMARY = "pred__A_with_mv__direct__lgbm"   # choisi sur la VALIDATION
BASE = "pred__B1"
lines = []


def out(t=""):
    lines.append(str(t))


def section(title, fn):
    out(f"\n{'=' * 10} {title} {'=' * 10}")
    try:
        fn()
    except Exception as e:
        out(f"ERREUR dans cette section : {type(e).__name__} : {e}")


FEE = te["fee"].to_numpy(float)
LOGT = np.log1p(FEE)
B = 2000
IDX = np.random.default_rng(42).integers(0, len(te), size=(B, len(te)))


def sq_err(p):
    return (LOGT - np.log1p(np.asarray(p, float))) ** 2


def abs_err(p):
    return np.abs(FEE - np.asarray(p, float)) / 1e6


def boot_rmse(p):
    return np.sqrt(sq_err(p)[IDX].mean(axis=1))


def boot_mae(p):
    return abs_err(p)[IDX].mean(axis=1)


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def X_of(d, cs, cats):
    X = d[cs].copy()
    for c in cs:
        if c in CAT:
            X[c] = pd.Categorical(X[c], categories=cats[c])
    return X


GROUPS = {
    "anciennete (contrat)": ["years_at_seller", "has_tenure", "tenure_bin"],
    "stats de jeu 12m": ["games_12m", "minutes_12m", "minutes_6m", "goals_p90",
                         "assists_p90", "cards_p90", "top5_minutes_share",
                         "has_stats_12m"],
    "club acheteur": ["log_buyer_squad_value", "buyer_squad_n", "log_squad_ratio",
                      "buyer_comp", "mv_share_buyer"],
    "club vendeur": ["log_seller_squad_excl", "seller_squad_n", "seller_comp",
                     "seller_is_top5", "log_squad_ratio"],
    "historique de valeur": ["log_mv_max_before", "mv_over_max", "log_mv_change_12m",
                             "days_since_val", "n_valuations_before"],
    "historique de transferts": ["n_prev_transfers", "has_prev_fee", "log_last_fee_prev"],
    "profil": ["age_at_transfer", "height_in_cm", "position", "sub_position",
               "foot", "nationality_grp"],
}


# ============ 1. Bootstrap : modeles vs baseline ============
def s_boot():
    names = [c for c in te.columns if c.startswith("pred__")]
    rows = []
    for c in names:
        r, m = boot_rmse(te[c]), boot_mae(te[c])
        row = {"model": c.replace("pred__", ""),
               "RMSE_log [IC95]": "%.3f [%.3f, %.3f]" % (np.sqrt(sq_err(te[c]).mean()), *ci(r)),
               "MAE_Meur [IC95]": "%.2f [%.2f, %.2f]" % (abs_err(te[c]).mean(), *ci(m))}
        if c != BASE:
            dr, dm = r - boot_rmse(te[BASE]), m - boot_mae(te[BASE])
            row["dRMSE vs B1 [IC95]"] = "%+.3f [%+.3f, %+.3f]" % (dr.mean(), *ci(dr))
            row["dMAE vs B1 [IC95]"] = "%+.2f [%+.2f, %+.2f]" % (dm.mean(), *ci(dm))
        rows.append((np.sqrt(sq_err(te[c]).mean()), row))
    out(pd.DataFrame([r for _, r in sorted(rows, key=lambda x: x[0])]).to_string(index=False))

    out("\nModele principal vs autres modeles A (difference de RMSE_log, IC95 apparie) :")
    rp = boot_rmse(te[PRIMARY])
    for c in names:
        if c.startswith("pred__A_") and c != PRIMARY:
            d = rp - boot_rmse(te[c])
            out("  vs %-36s %+.3f [%+.3f, %+.3f]" % (c.replace("pred__", ""), d.mean(), *ci(d)))
    out("  (un IC qui contient 0 = difference non significative)")


# ============ 2. Erreurs par segment ============
def s_seg():
    d = te.copy()
    p = d[PRIMARY].to_numpy(float)
    d["se_m"], d["se_b"] = sq_err(p), sq_err(d[BASE])
    d["ae_m"] = abs_err(p)
    d["biais_log"] = np.log1p(p) - np.log1p(d["fee"])          # >0 = surestimation
    d["ape"] = np.abs(d["fee"] - p) / d["fee"] * 100
    d["age_grp"] = pd.cut(d["age_at_transfer"], [0, 23, 28, 100],
                          labels=["<23", "23-28", "29+"], right=False)
    d["mv_band"] = pd.cut(d["mv"] / 1e6, [0, 2, 5, 10, 20, 40, 1000],
                          labels=["<2M", "2-5M", "5-10M", "10-20M", "20-40M", "40M+"],
                          right=False)
    vc = d["seller_comp"].value_counts()
    d["seller_grp"] = np.where(d["seller_comp"].map(vc) >= 25, d["seller_comp"], "OTHER")
    out("n < 30 : lecture a prendre avec prudence. biais_log > 0 = modele surestime.")
    for col in ["position", "age_grp", "mv_band", "buyer_comp", "seller_grp",
                "tenure_bin", "window"]:
        g = d.groupby(col, observed=True)
        t = pd.DataFrame({"n": g.size(), "MAE_Meur": g["ae_m"].mean(),
                          "MedAPE_%": g["ape"].median(), "biais_log": g["biais_log"].mean(),
                          "RMSE_modele": np.sqrt(g["se_m"].mean()),
                          "RMSE_B1": np.sqrt(g["se_b"].mean())})
        t["gain_%"] = (t["RMSE_modele"] / t["RMSE_B1"] - 1) * 100
        out(f"\n-- par {col} --")
        out(t.round(3).to_string())


# ============ 3. Intervalles de prediction ============
def s_interval():
    r = np.log1p(va["fee"].to_numpy(float)) - np.log1p(va[PRIMARY].to_numpy(float))
    q = {k: float(np.quantile(r, v)) for k, v in
         {"q05": .05, "q10": .10, "q50": .50, "q90": .90, "q95": .95}.items()}
    out("Quantiles de l'erreur log (validation, n=%d) : %s" % (len(r), {k: round(v, 3) for k, v in q.items()}))
    lp = np.log1p(te[PRIMARY].to_numpy(float))
    for lo, hi, lab in (("q10", "q90", "80%"), ("q05", "q95", "90%")):
        inside = (LOGT >= lp + q[lo]) & (LOGT <= lp + q[hi])
        out(f"Couverture reelle de l'intervalle {lab} sur le TEST : {inside.mean():.3f}")
    band = pd.cut(te["mv"] / 1e6, [0, 5, 10, 20, 1000], labels=["<5M", "5-10M", "10-20M", "20M+"], right=False)
    inside = (LOGT >= lp + q["q10"]) & (LOGT <= lp + q["q90"])
    out("\nCouverture de l'intervalle 80% par tranche de valeur marchande :")
    out(pd.DataFrame({"n": band.value_counts(), "couverture": pd.Series(inside).groupby(band, observed=True).mean()}).round(3).to_string())
    out("\nExemples d'intervalle 80% (EUR) :")
    for pred in (5e6, 10e6, 30e6):
        out("  prediction %5.0fM -> [%.1fM ; %.1fM]" % (pred / 1e6,
            np.expm1(np.log1p(pred) + q["q10"]) / 1e6, np.expm1(np.log1p(pred) + q["q90"]) / 1e6))
    with open("models/interval_quantiles.json", "w", encoding="utf-8") as f:
        json.dump(q, f, indent=2)
    out("\nQuantiles sauvegardes dans models/interval_quantiles.json (pour l'app, Phase 7).")


# ============ 4. Ablation par groupe de variables ============
def s_ablation():
    bundle = joblib.load("models/A_with_mv__direct__lgbm.joblib")
    cols, cats = bundle["cols"], bundle["cats"]
    params = bundle["model"].get_params()
    trva = mdata[mdata["split"].isin(["train", "valid"])]
    tt = mdata[mdata["split"] == "test"].reset_index(drop=True)
    assert (tt["transfer_id"].to_numpy() == te["transfer_id"].to_numpy()).all()

    def fit_pred(cs):
        preds = []
        for s in range(5):
            p = dict(params)
            p["random_state"] = s
            m = lgb.LGBMRegressor(**p).fit(X_of(trva, cs, cats), trva["y"].to_numpy())
            preds.append(m.predict(X_of(tt, cs, cats)))
        return np.clip(np.expm1(np.mean(preds, axis=0)), 0, None)

    full = fit_pred(cols)
    r_full = boot_rmse(full)
    rows = [{"groupe retire": "(aucun : toutes les variables)", "n_vars": 0,
             "RMSE_log": round(float(np.sqrt(sq_err(full).mean())), 3),
             "delta_%": 0.0, "delta IC95": "-", "P(retrait degrade)": "-"}]
    for g, gc in GROUPS.items():
        gc = [c for c in gc if c in cols]
        p = fit_pred([c for c in cols if c not in gc])
        d = boot_rmse(p) - r_full
        rows.append({"groupe retire": g, "n_vars": len(gc),
                     "RMSE_log": round(float(np.sqrt(sq_err(p).mean())), 3),
                     "delta_%": round((np.sqrt(sq_err(p).mean()) / np.sqrt(sq_err(full).mean()) - 1) * 100, 2),
                     "delta IC95": "[%+.3f, %+.3f]" % ci(d),
                     "P(retrait degrade)": round(float((d > 0).mean()), 3)})
    out("Moyenne de 5 graines. delta > 0 = le modele est PIRE sans ce groupe.")
    out("P(retrait degrade) proche de 1 = effet net ; proche de 0,5 = indiscernable du bruit.")
    out(pd.DataFrame(rows).to_string(index=False))


# ============ 5. Effet de l'anciennete (contrefactuel) ============
def s_tenure():
    bundle = joblib.load("models/A_with_mv__direct__lgbm.joblib")
    model, cols, cats = bundle["model"], bundle["cols"], bundle["cats"]
    X = X_of(te, cols, cats)

    def bin_of(t):
        return ("lt1" if t < 1 else "1-2" if t < 2 else "2-3" if t < 3
                else "3-4" if t < 4 else "4-5" if t < 5 else "5plus")

    ages = te["age_at_transfer"]
    masks = {"tous": ages.notna(), "<23": ages < 23,
             "23-28": (ages >= 23) & (ages < 28), "29+": ages >= 28}
    rows = []
    for gname, mask in masks.items():
        Xg, mv = X[mask.to_numpy()].copy(), te.loc[mask, "mv"].to_numpy(float)
        for t in (0.5, 1.5, 2.5, 3.5, 4.5, 6.0):
            Xc = Xg.copy()
            Xc["years_at_seller"] = t
            Xc["has_tenure"] = 1
            Xc["tenure_bin"] = pd.Categorical([bin_of(t)] * len(Xc), categories=cats["tenure_bin"])
            pred = np.clip(np.expm1(model.predict(Xc)), 0, None)
            rows.append({"age": f"{gname} (n={len(Xc)})", "annees": t,
                         "ratio": float(np.median(pred / mv))})
    out("Ratio median (fee predit / valeur marchande) quand on ne change QUE l'anciennete")
    out("chez le vendeur (tout le reste fixe). Effet isole, modele principal, jeu de test.\n")
    out(pd.DataFrame(rows).pivot(index="age", columns="annees", values="ratio").round(3).to_string())
    out("\nPour comparaison, ratios OBSERVES (Phase 4, non isoles) :")
    out("  <23 ans  : 1.64 (1-2 ans) -> 1.30 (2-3) -> 1.13 (3-4) -> 1.00 (4-5) -> 0.88 (5-7)")
    out("  23-28    : 1.27 -> 1.01 -> 0.98 -> 0.94 -> 0.83")


# ============ 6. SHAP ============
def s_shap():
    bundle = joblib.load("models/A_with_mv__direct__lgbm.joblib")
    model, cols, cats = bundle["model"], bundle["cols"], bundle["cats"]
    sv = shap.TreeExplainer(model).shap_values(X_of(te, cols, cats))
    imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    out("Importance SHAP (moyenne de |SHAP|, en unites de log(1+fee)) - top 20 :")
    out(imp.head(20).round(4).to_string())

    fmap = {"log_mv": "valeur marchande (niveau)"}
    for g, gc in GROUPS.items():
        for c in gc:
            fmap.setdefault(c, g)
    grp = {}
    for i, c in enumerate(cols):
        grp.setdefault(fmap.get(c, "autres"), []).append(i)
    gimp = pd.Series({g: np.abs(sv[:, ix]).sum(axis=1).mean() for g, ix in grp.items()})
    out("\nImportance par groupe (somme des |SHAP| par ligne, moyennee) :")
    out(gimp.sort_values(ascending=False).round(4).to_string())

    top = imp.head(15)[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top.index, top.values)
    plt.xlabel("mean |SHAP| (log(1+fee))")
    plt.title("Importance des variables - modele principal")
    plt.tight_layout()
    plt.savefig("reports/shap_top15.png", dpi=140)
    out("\nGraphique sauvegarde : reports/shap_top15.png")


section("1. BOOTSTRAP : MODELES VS BASELINE (test)", s_boot)
section("2. ERREURS PAR SEGMENT (modele principal, test)", s_seg)
section("3. INTERVALLES DE PREDICTION", s_interval)
section("4. ABLATION PAR GROUPE DE VARIABLES", s_ablation)
section("5. EFFET ISOLE DE L'ANCIENNETE CHEZ LE VENDEUR", s_tenure)
section("6. SHAP", s_shap)

with open("evaluate_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Termine : resultats dans evaluate_output.txt")
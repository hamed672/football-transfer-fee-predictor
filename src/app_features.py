import numpy as np
import pandas as pd

TOP5 = {"GB1", "ES1", "IT1", "L1", "FR1"}


def tenure_bin(years):
    if years is None or (isinstance(years, float) and np.isnan(years)):
        return "UNKNOWN"
    for hi, lab in ((1, "lt1"), (2, "1-2"), (3, "2-3"), (4, "3-4"), (5, "4-5")):
        if years < hi:
            return lab
    return "5plus"


def build_row(raw):
    """raw : valeurs brutes du formulaire (montants en EUR). Retourne les variables du modele."""
    nan = np.nan
    mv = float(raw["mv"])
    row = {}

    # profil
    row["age_at_transfer"] = float(raw["age"])
    row["height_in_cm"] = float(raw["height_cm"])
    row["n_prev_transfers"] = float(raw["n_prev_transfers"])
    for k in ("position", "sub_position", "foot", "nationality_grp", "window"):
        row[k] = raw[k]

    # historique de transferts
    lf = raw.get("last_fee_prev")
    has_fee = lf is not None and lf > 0
    row["has_prev_fee"] = int(has_fee)
    row["log_last_fee_prev"] = float(np.log1p(lf)) if has_fee else nan

    # anciennete chez le vendeur (proxy du contrat restant)
    yrs = raw.get("years_at_seller")
    row["years_at_seller"] = nan if yrs is None else float(yrs)
    row["has_tenure"] = 0 if yrs is None else 1
    row["tenure_bin"] = tenure_bin(None if yrs is None else float(yrs))

    # performance sur les 12 mois avant le transfert
    games, minutes = float(raw["games_12m"]), float(raw["minutes_12m"])
    row["games_12m"] = games
    row["minutes_12m"] = minutes
    row["minutes_6m"] = float(raw["minutes_6m"])
    enough = minutes >= 450
    for name in ("goals", "assists", "cards"):
        row[f"{name}_p90"] = float(raw[f"{name}_12m"]) / minutes * 90 if enough else nan
    row["top5_minutes_share"] = (float(raw["minutes_top5_12m"]) / minutes) if minutes > 0 else nan
    row["has_stats_12m"] = int(games > 0)

    # valeur marchande
    mx = max(float(raw["mv_max"]), mv)
    row["log_mv"] = float(np.log(mv))
    row["log_mv_max_before"] = float(np.log(mx))
    row["mv_over_max"] = mv / mx
    m12 = raw.get("mv_12m_ago")
    row["log_mv_change_12m"] = float(np.clip(np.log(mv / m12), -2, 4)) if m12 else nan
    row["days_since_val"] = float(raw["days_since_val"])
    row["n_valuations_before"] = float(raw["n_valuations"])

    # clubs
    bv, sv = float(raw["buyer_squad_value"]), float(raw["seller_squad_value"])
    row["log_buyer_squad_value"] = float(np.log(bv))
    row["buyer_squad_n"] = float(raw["buyer_squad_n"])
    row["seller_squad_n"] = float(raw["seller_squad_n"])
    row["log_seller_squad_excl"] = float(np.log1p(max(sv - mv, 0.0)))
    row["log_squad_ratio"] = float(np.clip(
        row["log_buyer_squad_value"] - row["log_seller_squad_excl"], -5, 12))
    row["mv_share_buyer"] = mv / bv
    row["buyer_comp"] = raw["buyer_comp"]
    row["seller_comp"] = raw["seller_comp"]
    row["seller_is_top5"] = int(raw["seller_comp"] in TOP5)
    return row


def build_frame(raw, bundle):
    cols, cats = bundle["cols"], bundle["cats"]
    row = build_row(raw)
    missing = [c for c in cols if c not in row]
    X = pd.DataFrame([{c: row.get(c, np.nan) for c in cols}])
    for c in bundle["cat_cols"]:
        if c in X.columns:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X, missing


def predict_with_interval(bundle, X):
    logs, contribs = [], []
    for m in bundle["models"]:
        logs.append(float(m.predict(X)[0]))
        contribs.append(m.predict(X, pred_contrib=True)[0])
    pred_log = float(np.mean(logs))
    c = np.mean(contribs, axis=0)

    fee = float(np.expm1(pred_log))
    edges, labels = bundle["bands"]["upper_edges"], bundle["bands"]["labels"]
    band = labels[0] if fee < edges[0] else labels[1] if fee < edges[1] else labels[2]
    q = bundle["quantiles"][band]

    def itv(lo, hi):
        return (max(float(np.expm1(pred_log + q[lo])), 0.0),
                float(np.expm1(pred_log + q[hi])))

    return {"fee": fee, "pred_log": pred_log, "band": band,
            "i80": itv("q10", "q90"), "i90": itv("q05", "q95"),
            "contrib": pd.Series(c[:-1], index=bundle["cols"]), "base": float(c[-1])}
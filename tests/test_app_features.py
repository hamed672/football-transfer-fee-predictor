import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from app_features import build_frame  # noqa: E402

bundle = joblib.load(ROOT / "models" / "final_model.joblib")
cols, cats = bundle["cols"], bundle["cats"]
df = pd.read_parquet(ROOT / "data" / "model_data.parquet")

need = ["age_at_transfer", "height_in_cm", "years_at_seller", "log_mv_max_before",
        "days_since_val", "log_seller_squad_excl", "log_buyer_squad_value",
        "n_valuations_before", "buyer_squad_n", "seller_squad_n"]
d = df.dropna(subset=need).sample(300, random_state=0).reset_index(drop=True)


def nn(x):
    return None if pd.isna(x) else float(x)


def raw_from_row(r):
    m = float(r["minutes_12m"])

    def per90(name):
        return 0.0 if pd.isna(r[name]) else float(r[name]) * m / 90

    return {
        "age": r["age_at_transfer"], "height_cm": r["height_in_cm"],
        "n_prev_transfers": r["n_prev_transfers"],
        "position": r["position"], "sub_position": r["sub_position"], "foot": r["foot"],
        "nationality_grp": r["nationality_grp"], "window": r["window"],
        "last_fee_prev": None if pd.isna(r["log_last_fee_prev"]) else float(np.expm1(r["log_last_fee_prev"])),
        "years_at_seller": nn(r["years_at_seller"]),
        "games_12m": r["games_12m"], "minutes_12m": m, "minutes_6m": r["minutes_6m"],
        "minutes_top5_12m": 0.0 if pd.isna(r["top5_minutes_share"]) else float(r["top5_minutes_share"]) * m,
        "goals_12m": per90("goals_p90"), "assists_12m": per90("assists_p90"),
        "cards_12m": per90("cards_p90"),
        "mv": r["mv"], "mv_max": float(np.exp(r["log_mv_max_before"])),
        "mv_12m_ago": None if pd.isna(r["log_mv_change_12m"]) else float(r["mv"] / np.exp(r["log_mv_change_12m"])),
        "days_since_val": r["days_since_val"], "n_valuations": r["n_valuations_before"],
        "buyer_squad_value": float(np.exp(r["log_buyer_squad_value"])),
        "buyer_squad_n": r["buyer_squad_n"], "seller_squad_n": r["seller_squad_n"],
        "seller_squad_value": float(np.expm1(r["log_seller_squad_excl"]) + r["mv"]),
        "buyer_comp": r["buyer_comp"], "seller_comp": r["seller_comp"],
    }


built = pd.concat([build_frame(raw_from_row(r), bundle)[0] for _, r in d.iterrows()],
                  ignore_index=True)
ref = d[cols].copy()
for c in bundle["cat_cols"]:
    ref[c] = pd.Categorical(ref[c].astype(str), categories=cats[c])

bad = {}
for c in cols:
    if c in bundle["cat_cols"]:
        n = int((built[c].astype(str).to_numpy() != ref[c].astype(str).to_numpy()).sum())
    else:
        a, b = built[c].to_numpy(float), ref[c].to_numpy(float)
        n = int((~np.isclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)).sum())
    if n:
        bad[c] = n

p_built = np.mean([m.predict(built) for m in bundle["models"]], axis=0)
p_ref = np.mean([m.predict(ref) for m in bundle["models"]], axis=0)
diff = float(np.abs(p_built - p_ref).max())

print(f"Lignes testees : {len(d)}")
print("Variables en desaccord (colonne : nb de lignes) :", bad if bad else "AUCUNE")
print(f"Ecart maximal de prediction (log) : {diff:.2e}")
print("TEST OK" if not bad and diff < 1e-6 else "TEST ECHOUE : ne lance pas l'application avant correction")
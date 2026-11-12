import json
import numpy as np
import pandas as pd

df = pd.read_parquet("data/features.parquet")
df["transfer_date"] = pd.to_datetime(df["transfer_date"])
lines = []


def out(text=""):
    lines.append(str(text))


# ---------- Decoupage temporel ----------
d = df["transfer_date"]
df["split"] = np.select([d < "2023-07-01", d < "2024-07-01"],
                        ["train", "valid"], default="test")
train = df["split"] == "train"

# ---------- Transformations ----------
df["log_mv_max_before"] = np.log(df["mv_max_before"])
df["log_mv_change_12m"] = np.log(df["mv_change_12m"]).clip(-2, 4)
df["has_prev_fee"] = df["log_last_fee_prev"].notna().astype(int)

df["years_at_seller"] = df["days_at_seller"] / 365.25
df["has_tenure"] = df["years_at_seller"].notna().astype(int)
df["tenure_bin"] = pd.cut(df["years_at_seller"], [0, 1, 2, 3, 4, 5, 100],
                          labels=["lt1", "1-2", "2-3", "3-4", "4-5", "5plus"],
                          right=False).astype(str)
df.loc[df["years_at_seller"].isna(), "tenure_bin"] = "UNKNOWN"

seller_excl = (df["seller_squad_value"] - df["mv"]).clip(lower=0)
df["log_seller_squad_excl"] = np.log1p(seller_excl)
df["log_squad_ratio"] = (df["log_buyer_squad_value"]
                         - df["log_seller_squad_excl"]).clip(-5, 12)

# nationalites : les plus frequentes calculees sur le train uniquement
top_nat = df.loc[train, "country_of_citizenship"].value_counts().head(12).index
df["nationality_grp"] = np.where(df["country_of_citizenship"].isin(top_nat),
                                 df["country_of_citizenship"], "OTHER")
df.loc[df["country_of_citizenship"].isna(), "nationality_grp"] = "UNKNOWN"

CAT = ["position", "sub_position", "foot", "buyer_comp", "seller_comp",
       "window", "nationality_grp", "tenure_bin"]
for c in CAT:
    df[c] = df[c].fillna("UNKNOWN").astype(str)

NUM_COMMON = ["age_at_transfer", "height_in_cm", "n_prev_transfers",
              "has_prev_fee", "log_last_fee_prev", "years_at_seller", "has_tenure",
              "games_12m", "minutes_12m", "minutes_6m", "goals_p90",
              "assists_p90", "cards_p90", "top5_minutes_share", "has_stats_12m",
              "n_valuations_before", "log_buyer_squad_value",
              "log_seller_squad_excl", "log_squad_ratio",
              "buyer_squad_n", "seller_squad_n", "seller_is_top5"]
NUM_MV = ["log_mv", "log_mv_max_before", "mv_over_max",
          "log_mv_change_12m", "days_since_val", "mv_share_buyer"]

FEATURES_A = NUM_COMMON + NUM_MV + CAT      # avec valeur marchande
FEATURES_B = NUM_COMMON + CAT               # sans valeur marchande

# ---------- Controles de coherence ----------
assert df["y"].notna().all(), "cible manquante"
assert df["transfer_id"].is_unique, "doublons de transferts"
for name in ("fee", "y", "transfer_id", "split"):
    assert name not in FEATURES_A and name not in FEATURES_B, f"{name} dans les features"
assert all("mv" not in c for c in FEATURES_B), "valeur marchande dans le jeu B"
assert set(FEATURES_A) <= set(df.columns) and set(FEATURES_B) <= set(df.columns)
tr_max = df.loc[df["split"] == "train", "transfer_date"].max()
va = df.loc[df["split"] == "valid", "transfer_date"]
te = df.loc[df["split"] == "test", "transfer_date"]
assert tr_max < va.min() and va.max() < te.min(), "decoupage non temporel"
out("Controles de coherence : OK")

# ---------- Rapport sur le decoupage ----------
out("\n=== DECOUPAGE TEMPOREL ===")
g = df.groupby("split")
rep = pd.DataFrame({
    "n": g.size(),
    "date_min": g["transfer_date"].min().dt.date,
    "date_max": g["transfer_date"].max().dt.date,
    "fee_median_Meur": (g["fee"].median() / 1e6).round(2),
    "fee_mean_Meur": (g["fee"].mean() / 1e6).round(2),
    "median_fee_over_mv": g.apply(lambda x: (x["fee"] / x["mv"]).median()).round(3),
}).loc[["train", "valid", "test"]]
out(rep.to_string())

out("\n=== MANQUANTS PAR JEU DE VARIABLES (train) ===")
nan_rate = df.loc[train, FEATURES_A].isna().mean().round(3)
out(nan_rate[nan_rate > 0].to_string())


# ---------- Baselines ----------
def metrics(fee_true, fee_pred):
    yt, yp = np.log1p(fee_true), np.log1p(fee_pred)
    sse = ((yt - yp) ** 2).sum()
    sst = ((yt - yt.mean()) ** 2).sum()
    return {
        "MAE_Meur": np.abs(fee_true - fee_pred).mean() / 1e6,
        "RMSE_log": np.sqrt(((yt - yp) ** 2).mean()),
        "R2_log": 1 - sse / sst,
        "MedAPE_%": np.median(np.abs(fee_true - fee_pred) / fee_true) * 100,
    }


ratio_train = (df.loc[train, "fee"] / df.loc[train, "mv"]).median()
out(f"\nRatio median fee / valeur marchande (train) : {ratio_train:.3f}")

rows = []
for split in ("valid", "test"):
    s = df[df["split"] == split]
    for name, pred in (("B1 fee = valeur marchande", s["mv"]),
                       ("B2 fee = valeur x ratio train", s["mv"] * ratio_train)):
        m = metrics(s["fee"].values, pred.values)
        rows.append({"split": split, "baseline": name, **m})
out("\n=== BASELINES A BATTRE ===")
out(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------- Sauvegarde ----------
ID_COLS = ["transfer_id", "player_id", "transfer_date", "from_club_name",
           "to_club_name", "fee", "mv", "y", "split"]
keep = ID_COLS + sorted(set(FEATURES_A))
df[keep].to_parquet("data/model_data.parquet", index=False)
with open("data/feature_sets.json", "w", encoding="utf-8") as f:
    json.dump({"A_with_mv": FEATURES_A, "B_without_mv": FEATURES_B,
               "categorical": CAT}, f, indent=2)
out(f"\nFichiers ecrits : data/model_data.parquet ({len(df)} lignes), data/feature_sets.json")

with open("make_dataset_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Termine : resultats dans make_dataset_output.txt")
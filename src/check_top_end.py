import json

import numpy as np
import pandas as pd

oof = pd.read_parquet("data/oof_predictions.parquet")
md = pd.read_parquet("data/model_data.parquet")
with open("models/interval_quantiles_by_band.json", encoding="utf-8") as f:
    q = json.load(f)["15M+"]

info = md[["transfer_id", "from_club_name", "to_club_name", "age_at_transfer"]]
d = oof.merge(info, on="transfer_id", how="left")
d["fee_over_mv"] = d["fee"] / d["mv"]
d["pred_over_mv"] = d["pred_fee"] / d["mv"]
d["bias_log"] = -d["r"]                      # > 0 : le modele surestime
d["in80"] = (d["r"] >= q["q10"]) & (d["r"] <= q["q90"])
bins = [0, 10e6, 20e6, 40e6, 60e6, 80e6, 1e12]
labels = ["<10M", "10-20M", "20-40M", "40-60M", "60-80M", "80M+"]
d["mv_band"] = pd.cut(d["mv"], bins, labels=labels, right=False)

lines = []
lines.append("=== HORS ECHANTILLON (2020-2026) PAR TRANCHE DE VALEUR MARCHANDE ===")
g = d.groupby("mv_band", observed=True)
t = pd.DataFrame({
    "n": g.size(),
    "fee/mv reel (mediane)": g["fee_over_mv"].median(),
    "fee/mv predit (mediane)": g["pred_over_mv"].median(),
    "biais_log moyen": g["bias_log"].mean(),
    "part sous-estimee": g["bias_log"].apply(lambda x: (x < 0).mean()),
})
lines.append(t.round(3).to_string())

lines.append("\n=== MEME ANALYSE, MOINS DE 23 ANS SEULEMENT ===")
y = d[d["age_at_transfer"] < 23].groupby("mv_band", observed=True)
t2 = pd.DataFrame({"n": y.size(),
                   "fee/mv reel (mediane)": y["fee_over_mv"].median(),
                   "fee/mv predit (mediane)": y["pred_over_mv"].median(),
                   "biais_log moyen": y["bias_log"].mean()})
lines.append(t2.round(3).to_string())

lines.append("\n=== NOMBRE DE TRANSFERTS PAR TRANCHE DANS LA BASE COMPLETE ===")
lines.append(pd.cut(md["mv"], bins, labels=labels, right=False).value_counts().sort_index().to_string())

lines.append("\n=== COUVERTURE 80% (quantiles de la tranche 15M+) POUR LES HAUTES VALEURS ===")
for lab, m in (("mv >= 40M", d["mv"] >= 40e6), ("mv >= 60M", d["mv"] >= 60e6)):
    lines.append(f"{lab} : n={int(m.sum())}  couverture={d.loc[m, 'in80'].mean():.3f}")

lines.append("\n=== TRANSFERTS AVEC mv >= 60M (hors echantillon) ===")
top = d[d["mv"] >= 60e6].sort_values("mv", ascending=False)
top = top.assign(date=top["transfer_date"].dt.date, fee_M=(top["fee"] / 1e6).round(1),
                 pred_M=(top["pred_fee"] / 1e6).round(1), mv_M=(top["mv"] / 1e6).round(1),
                 age=top["age_at_transfer"].round(1))
lines.append(top[["date", "from_club_name", "to_club_name", "age", "mv_M", "fee_M", "pred_M"]]
             .head(30).to_string(index=False))

with open("check_top_end_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Termine : resultats dans check_top_end_output.txt")
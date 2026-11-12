import numpy as np
import pandas as pd

df = pd.read_parquet("data/features.parquet")
df["years_at_seller"] = df["days_at_seller"] / 365.25
df["ratio"] = df["fee"] / df["mv"]          # fee rapporte a la valeur marchande
df["lr"] = np.log(df["ratio"])

bins = [0, 1, 2, 3, 4, 5, 7, 100]
labels = ["<1 an", "1-2", "2-3", "3-4", "4-5", "5-7", "7+"]
df["tenure"] = pd.cut(df["years_at_seller"], bins=bins, labels=labels, right=False)
df["age_grp"] = pd.cut(df["age_at_transfer"], [0, 23, 28, 100],
                       labels=["<23", "23-28", "29+"], right=False)

lines = []


def out(t=""):
    lines.append(str(t))


def table(g):
    return g.agg(n=("ratio", "size"),
                 ratio_median=("ratio", "median"),
                 log_ratio_mean=("lr", "mean")).round(3)


out("=== RATIO fee / valeur marchande SELON L'ANCIENNETE CHEZ LE VENDEUR ===")
out(table(df.groupby("tenure", observed=True)).to_string())
out(f"\nanciennete inconnue : {int(df['years_at_seller'].isna().sum())} lignes")

out("\n=== MEME CHOSE, PAR TRANCHE D'AGE (pour limiter l'effet de l'age) ===")
out(table(df.groupby(["age_grp", "tenure"], observed=True)).to_string())

out("\n=== PAR PERIODE (stabilite de l'effet) ===")
df["period"] = np.where(df["transfer_date"] < "2021-07-01", "2017-2021", "2021+")
out(table(df.groupby(["period", "tenure"], observed=True)).to_string())

out("\n=== CORRELATION DE RANG : anciennete vs log(fee/valeur) ===")
x = df.dropna(subset=["years_at_seller"])
out(f"Spearman : {x['years_at_seller'].corr(x['lr'], method='spearman'):.3f}  (n={len(x)})")

with open("check_contract_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Termine : resultats dans check_contract_output.txt")
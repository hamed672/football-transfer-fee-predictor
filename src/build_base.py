import duckdb
import numpy as np
import pandas as pd

DB = "data/transfermarkt-datasets.duckdb"
MIN_FEE = 500_000          # seuil minimal de montant (EUR), a tester ensuite
START = "2017-07-01"

con = duckdb.connect(DB, read_only=True)
lines = []


def out(text=""):
    lines.append(str(text))


SQL = f"""
WITH raw AS (
    SELECT player_id, transfer_date, transfer_season, from_club_id, to_club_id,
           from_club_name, to_club_name,
           CAST(transfer_fee AS DOUBLE)        AS fee,
           CAST(market_value_in_eur AS DOUBLE) AS mv_tm
    FROM transfers
    WHERE transfer_date >= DATE '{START}'
      AND transfer_date <= current_date
      AND transfer_fee > 0
      AND player_id IS NOT NULL
      AND to_club_id IS NOT NULL
    QUALIFY row_number() OVER (
        PARTITION BY player_id, transfer_date, from_club_id, to_club_id
        ORDER BY transfer_fee DESC) = 1
),
t AS (
    SELECT row_number() OVER (ORDER BY player_id, transfer_date,
                                       from_club_id, to_club_id) AS transfer_id, *
    FROM raw
),
cg AS (
    SELECT competition_id, date, home_club_id AS club_id FROM games
    WHERE competition_id IN ('GB1','ES1','IT1','L1','FR1')
    UNION ALL
    SELECT competition_id, date, away_club_id AS club_id FROM games
    WHERE competition_id IN ('GB1','ES1','IT1','L1','FR1')
),
scope AS (
    SELECT t.transfer_id, arg_min(cg.competition_id, cg.date) AS buyer_comp
    FROM t
    JOIN cg ON cg.club_id = t.to_club_id
           AND cg.date > t.transfer_date
           AND cg.date <= t.transfer_date + INTERVAL 200 DAY
    GROUP BY t.transfer_id
),
val AS (
    SELECT t.transfer_id,
           v.market_value_in_eur AS mv_val,
           v.date AS mv_date,
           v.current_club_id AS mv_club_id,
           v.player_club_domestic_competition_id AS mv_comp
    FROM t
    ASOF LEFT JOIN player_valuations v
      ON t.player_id = v.player_id AND t.transfer_date > v.date
)
SELECT t.*,
       s.buyer_comp,
       val.mv_val, val.mv_date,
       coalesce(CASE WHEN val.mv_club_id = t.from_club_id THEN val.mv_comp END,
                cs.domestic_competition_id)                      AS seller_comp,
       p.position, p.sub_position, p.foot, p.height_in_cm,
       p.country_of_citizenship,
       date_diff('day', CAST(p.date_of_birth AS DATE), t.transfer_date) / 365.25
                                                                 AS age_at_transfer,
       EXISTS (SELECT 1 FROM transfers b
               WHERE b.player_id = t.player_id
                 AND b.from_club_id = t.to_club_id
                 AND b.to_club_id = t.from_club_id
                 AND b.transfer_date > t.transfer_date
                 AND b.transfer_date <= t.transfer_date + INTERVAL 750 DAY)
                                                                 AS is_round_trip,
       (SELECT count(*) FROM transfers b
        WHERE b.player_id = t.player_id
          AND b.transfer_date < t.transfer_date)                 AS n_prev_transfers
FROM t
LEFT JOIN scope s   ON s.transfer_id = t.transfer_id
LEFT JOIN val       ON val.transfer_id = t.transfer_id
LEFT JOIN players p ON p.player_id = t.player_id
LEFT JOIN clubs cs  ON CAST(t.from_club_id AS VARCHAR) = cs.club_id
"""

df = con.sql(SQL).df()
df["transfer_date"] = pd.to_datetime(df["transfer_date"])
df["mv_date"] = pd.to_datetime(df["mv_date"])

# ---------- Entonnoir de filtrage ----------
out("=== ENTONNOIR DE FILTRAGE ===")
d = df
out(f"1. transferts avec montant > 0 depuis {START:<25} {len(d):>6}")
d = d[d["buyer_comp"].notna()]
out(f"2. acheteur en Top 5 (match de ligue sous 200 j)       {len(d):>6}")
d = d[d["fee"] >= MIN_FEE]
out(f"3. montant >= {MIN_FEE:,} EUR                          {len(d):>6}")
d = d[~d["is_round_trip"]]
out(f"4. hors prets probables (aller-retour < 750 j)         {len(d):>6}")
d = d[(d["mv_val"] > 0) | (d["mv_tm"] > 0)]
out(f"5. valeur marchande disponible                         {len(d):>6}")

out("\n=== SENSIBILITE AU SEUIL DE MONTANT (apres etapes 2, 4, 5) ===")
tmp = df[df["buyer_comp"].notna() & ~df["is_round_trip"]
         & ((df["mv_val"] > 0) | (df["mv_tm"] > 0))]
for thr in (250_000, 500_000, 1_000_000):
    out(f"seuil {thr:>9,} EUR : {int((tmp['fee'] >= thr).sum())} transferts")

# ---------- Variables derivees ----------
d = d.copy()
d["y"] = np.log1p(d["fee"])
d["transfer_year"] = d["transfer_date"].dt.year
d["transfer_month"] = d["transfer_date"].dt.month
d["window"] = np.where(d["transfer_month"].isin([12, 1, 2]), "winter", "summer")
d["days_since_val"] = (d["transfer_date"] - d["mv_date"]).dt.days

# ---------- Controles de qualite ----------
out("\n=== DISTRIBUTION DES MONTANTS (millions EUR) ===")
out((d["fee"] / 1e6).describe(percentiles=[.1, .25, .5, .75, .9, .99]).round(2).to_string())

out("\n=== VALEUR MARCHANDE : transfers.market_value vs player_valuations ===")
for col in ("mv_val", "mv_tm"):
    x = d[d[col] > 0]
    c = np.corrcoef(np.log(x["fee"]), np.log(x[col]))[0, 1]
    out(f"corr log(fee) vs log({col}) : {c:.3f}   (n={len(x)})")
both = d[(d["mv_val"] > 0) & (d["mv_tm"] > 0)]
out(f"lignes avec les deux valeurs : {len(both)}")
out(f"part ou mv_tm == mv_val exactement : {(both['mv_tm'] == both['mv_val']).mean():.3f}")
out(f"ratio median mv_tm / mv_val : {(both['mv_tm'] / both['mv_val']).median():.3f}")
out(f"jours median depuis derniere valorisation : {d['days_since_val'].median():.0f}")
out(f"part avec derniere valorisation > 365 j : {(d['days_since_val'] > 365).mean():.3f}")

out("\n=== REPARTITIONS ===")
out("-- par annee --")
out(d["transfer_year"].value_counts().sort_index().to_string())
out("-- par championnat acheteur --")
out(d["buyer_comp"].value_counts().to_string())
out("-- par championnat vendeur (top 12) --")
out(d["seller_comp"].fillna("INCONNU").value_counts().head(12).to_string())

out("\n=== VALEURS MANQUANTES (part) ===")
cols = ["age_at_transfer", "position", "sub_position", "foot",
        "height_in_cm", "seller_comp", "mv_val", "mv_tm"]
out(d[cols].isna().mean().round(3).to_string())

d.to_parquet("data/base.parquet", index=False)
out(f"\nFichier ecrit : data/base.parquet ({len(d)} lignes, {d.shape[1]} colonnes)")

with open("build_base_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Termine : {len(d)} lignes, resultats dans build_base_output.txt")
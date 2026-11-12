import duckdb
import numpy as np
import pandas as pd

DB = "data/transfermarkt-datasets.duckdb"
TOP5 = "('GB1','ES1','IT1','L1','FR1')"

con = duckdb.connect(DB, read_only=True)
base = pd.read_parquet("data/base.parquet")
base["transfer_date"] = pd.to_datetime(base["transfer_date"])
base["mv_date"] = pd.to_datetime(base["mv_date"])

con.register("base_raw", base[["transfer_id", "player_id", "transfer_date",
                               "from_club_id", "to_club_id", "mv_val", "mv_tm"]])

B = """
b AS (
    SELECT transfer_id,
           CAST(player_id AS INTEGER)     AS player_id,
           CAST(transfer_date AS DATE)    AS td,
           CAST(from_club_id AS INTEGER)  AS from_club_id,
           CAST(to_club_id AS INTEGER)    AS to_club_id,
           coalesce(mv_val, mv_tm)        AS mv
    FROM base_raw
)
"""
lines = []


def out(text=""):
    lines.append(str(text))


# ---------- 1. Performance sur les 12 mois AVANT le transfert ----------
perf = con.sql(f"""
WITH {B}
SELECT b.transfer_id,
       count(a.game_id)                               AS games_12m,
       coalesce(sum(a.minutes_played), 0)             AS minutes_12m,
       coalesce(sum(a.goals), 0)                      AS goals_12m,
       coalesce(sum(a.assists), 0)                    AS assists_12m,
       coalesce(sum(a.yellow_cards + a.red_cards), 0) AS cards_12m,
       coalesce(sum(a.minutes_played)
                FILTER (WHERE a.date >= b.td - INTERVAL 182 DAY), 0) AS minutes_6m,
       coalesce(sum(a.minutes_played)
                FILTER (WHERE a.competition_id IN {TOP5}), 0)        AS minutes_top5_12m
FROM b
LEFT JOIN appearances a
       ON a.player_id = b.player_id
      AND a.date < b.td
      AND a.date >= b.td - INTERVAL 365 DAY
GROUP BY b.transfer_id
""").df()

# ---------- 2. Historique de valeur du joueur ----------
valh = con.sql(f"""
WITH {B}
SELECT b.transfer_id,
       max(v.market_value_in_eur) AS mv_max_before,
       count(v.date)              AS n_valuations_before
FROM b
LEFT JOIN player_valuations v
       ON v.player_id = b.player_id AND v.date < b.td
GROUP BY b.transfer_id
""").df()

mv12 = con.sql(f"""
WITH {B},
b12 AS (SELECT transfer_id, player_id, td,
               CAST(td - INTERVAL 365 DAY AS DATE) AS t12 FROM b)
SELECT b12.transfer_id,
       v.market_value_in_eur AS mv_12m_ago,
       v.date                AS mv_12m_date,
       b12.t12
FROM b12
ASOF LEFT JOIN player_valuations v
  ON b12.player_id = v.player_id AND b12.t12 >= v.date
""").df()

# ---------- 3. Historique de transferts du joueur ----------
hist = con.sql(f"""
WITH {B}
SELECT b.transfer_id,
       arg_max(CAST(p.transfer_fee AS DOUBLE), p.transfer_date)
            FILTER (WHERE p.transfer_fee > 0)                     AS last_fee_prev,
       max(p.transfer_date) FILTER (WHERE p.to_club_id = b.from_club_id) AS last_arrival_seller
FROM b
LEFT JOIN transfers p
       ON p.player_id = b.player_id AND p.transfer_date < b.td
GROUP BY b.transfer_id
""").df()

# ---------- 4. Force des clubs a la date du transfert ----------
squad = con.sql(f"""
WITH {B},
sides AS (
    SELECT transfer_id, 'buyer'  AS side, td, to_club_id   AS club_id FROM b
    UNION ALL
    SELECT transfer_id, 'seller' AS side, td, from_club_id AS club_id FROM b
    WHERE from_club_id IS NOT NULL
),
cand AS (
    SELECT s.transfer_id, s.side, s.td, s.club_id, v.player_id, v.date,
           v.market_value_in_eur AS val
    FROM sides s
    JOIN player_valuations v
      ON v.current_club_id = s.club_id
     AND v.date < s.td
     AND v.date >= s.td - INTERVAL 365 DAY
    QUALIFY row_number() OVER (PARTITION BY s.transfer_id, s.side, v.player_id
                               ORDER BY v.date DESC) = 1
),
valid AS (
    SELECT c.* FROM cand c
    WHERE NOT EXISTS (
        SELECT 1 FROM player_valuations v2
        WHERE v2.player_id = c.player_id
          AND v2.date > c.date AND v2.date < c.td
          AND v2.current_club_id <> c.club_id)
)
SELECT transfer_id, side,
       sum(val)  AS squad_value,
       count(*)  AS squad_n,
       max(val)  AS squad_max
FROM valid
GROUP BY transfer_id, side
""").df()

sq = squad.pivot(index="transfer_id", columns="side",
                 values=["squad_value", "squad_n", "squad_max"])
sq.columns = [f"{side}_{name}" for name, side in sq.columns]
sq = sq.reset_index()

# ---------- Assemblage ----------
df = (base.merge(perf, on="transfer_id", how="left")
          .merge(valh, on="transfer_id", how="left")
          .merge(mv12, on="transfer_id", how="left")
          .merge(hist, on="transfer_id", how="left")
          .merge(sq, on="transfer_id", how="left"))

df["mv"] = df["mv_val"].fillna(df["mv_tm"]).astype(float)

# ---------- Variables derivees ----------
df["log_mv"] = np.log(df["mv"])
df["has_stats_12m"] = (df["games_12m"] > 0).astype(int)

enough = df["minutes_12m"] >= 450          # seuil minimal pour des taux par 90 min
for col in ("goals", "assists", "cards"):
    df[f"{col}_p90"] = np.where(enough, df[f"{col}_12m"] / df["minutes_12m"] * 90, np.nan)
df["top5_minutes_share"] = np.where(df["minutes_12m"] > 0,
                                    df["minutes_top5_12m"] / df["minutes_12m"], np.nan)

df["mv_max_before"] = df["mv_max_before"].astype(float)
df["mv_over_max"] = df["mv"] / df["mv_max_before"]

gap = (pd.to_datetime(df["t12"]) - pd.to_datetime(df["mv_12m_date"])).dt.days
ok12 = df["mv_12m_ago"].notna() & (gap <= 270)      # valorisation de reference pas trop ancienne
df["mv_change_12m"] = np.where(ok12, df["mv"] / df["mv_12m_ago"].astype(float), np.nan)

df["log_last_fee_prev"] = np.log1p(df["last_fee_prev"])
df["days_at_seller"] = (df["transfer_date"] - pd.to_datetime(df["last_arrival_seller"])).dt.days

df["log_buyer_squad_value"] = np.log(df["buyer_squad_value"])
df["log_seller_squad_value"] = np.log(df["seller_squad_value"])
df["log_squad_ratio"] = df["log_buyer_squad_value"] - df["log_seller_squad_value"]
df["mv_share_buyer"] = df["mv"] / df["buyer_squad_value"]
df["seller_is_top5"] = df["seller_comp"].isin(["GB1", "ES1", "IT1", "L1", "FR1"]).astype(int)
df["seller_comp"] = df["seller_comp"].fillna("INCONNU")

# ---------- Controles anti-fuite ----------
out("=== CONTROLES ANTI-FUITE ===")
td = df["transfer_date"]
checks = {
    "derniere valorisation (mv_date)": pd.to_datetime(df["mv_date"]),
    "valorisation 12 mois avant (mv_12m_date)": pd.to_datetime(df["mv_12m_date"]),
    "derniere arrivee chez le vendeur (last_arrival_seller)": pd.to_datetime(df["last_arrival_seller"]),
}

leak = False
for name, s in checks.items():
    mask = s.notna() & td.notna()
    n_viol = int((s[mask] >= td[mask]).sum())     # date de la feature >= date du transfert
    out(f"{name} : {n_viol} violation(s) sur {int(mask.sum())} lignes comparees")
    leak = leak or n_viol > 0

out(f"FUITE DETECTEE : {leak}")
print(f"Fuite detectee : {leak}")

# ---------- Rapport ----------
new_cols = ["games_12m", "minutes_12m", "minutes_6m", "goals_p90", "assists_p90",
            "cards_p90", "top5_minutes_share", "has_stats_12m", "mv_max_before",
            "mv_over_max", "n_valuations_before", "mv_change_12m",
            "log_last_fee_prev", "days_at_seller", "buyer_squad_value",
            "seller_squad_value", "buyer_squad_n", "seller_squad_n",
            "log_squad_ratio", "mv_share_buyer"]

out("\n=== VALEURS MANQUANTES (part) ===")
out(df[new_cols].isna().mean().round(3).to_string())

out("\n=== STATISTIQUES DESCRIPTIVES ===")
out(df[new_cols].describe(percentiles=[.5]).T[["count", "mean", "50%", "max"]]
    .round(2).to_string())

out("\n=== CORRELATION DE RANG (Spearman) AVEC y = log(1+fee) ===")
num = new_cols + ["log_mv", "age_at_transfer", "height_in_cm",
                  "n_prev_transfers", "days_since_val", "transfer_year"]
corr = df[num + ["y"]].corr(method="spearman")["y"].drop("y").sort_values(key=abs, ascending=False)
out(corr.round(3).to_string())

out("\n=== VALEUR DE L'EFFECTIF ACHETEUR (M EUR, mediane) PAR CHAMPIONNAT ===")
out((df.groupby("buyer_comp")["buyer_squad_value"].median() / 1e6).round(0).to_string())

out("\n=== VALEUR DE L'EFFECTIF VENDEUR (M EUR, mediane) PAR CHAMPIONNAT (top 8) ===")
top = df["seller_comp"].value_counts().head(8).index
out((df[df["seller_comp"].isin(top)].groupby("seller_comp")["seller_squad_value"]
     .median() / 1e6).round(0).to_string())

df.to_parquet("data/features.parquet", index=False)
out(f"\nFichier ecrit : data/features.parquet ({len(df)} lignes, {df.shape[1]} colonnes)")

with open("build_features_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Termine : {len(df)} lignes, resultats dans build_features_output.txt")
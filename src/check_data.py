import duckdb

con = duckdb.connect("data/transfermarkt-datasets.duckdb", read_only=True)
lines = []

BASE = """
WITH base AS (
    SELECT t.player_id, t.from_club_id, t.transfer_date,
           CAST(t.transfer_fee AS DOUBLE)         AS fee,
           CAST(t.market_value_in_eur AS DOUBLE)  AS mv
    FROM transfers t
    JOIN clubs c ON CAST(t.to_club_id AS VARCHAR) = c.club_id
    WHERE c.domestic_competition_id IN ('GB1','ES1','IT1','L1','FR1')
      AND t.transfer_date >= DATE '2017-07-01'
      AND t.transfer_date <= current_date
      AND t.transfer_fee > 0
)
"""


def show(title, sql):
    lines.append(f"\n=== {title} ===")
    try:
        lines.append(con.sql(sql).df().to_string(index=False))
    except Exception as e:
        lines.append(f"ERREUR : {e}")


show("DESCRIBE appearances", "DESCRIBE appearances")
show("DESCRIBE games", "DESCRIBE games")

show("Transferts datés dans le futur",
     "SELECT count(*) AS n_future FROM transfers WHERE transfer_date > current_date")

show("Distribution des montants (EUR)", BASE + """
    SELECT count(*) AS n,
           min(fee) AS min_fee,
           quantile_cont(fee, 0.10) AS p10,
           quantile_cont(fee, 0.25) AS p25,
           quantile_cont(fee, 0.50) AS median,
           quantile_cont(fee, 0.75) AS p75,
           quantile_cont(fee, 0.90) AS p90,
           quantile_cont(fee, 0.99) AS p99,
           max(fee) AS max_fee
    FROM base""")

show("Valeur marchande dans transfers (couverture et corrélation log)", BASE + """
    SELECT count(*) AS n,
           count(mv) AS n_with_mv,
           round(100.0 * count(mv) / count(*), 1) AS pct_with_mv,
           corr(ln(fee), ln(mv)) FILTER (WHERE mv > 0) AS corr_log_fee_log_mv
    FROM base""")

show("Aller-retours (prêts probables) depuis 2017", """
    SELECT count(*) AS n_pairs,
           count(*) FILTER (WHERE a.transfer_fee > 0) AS n_pairs_with_fee_on_first
    FROM transfers a
    JOIN transfers b
      ON a.player_id = b.player_id
     AND a.to_club_id = b.from_club_id
     AND a.from_club_id = b.to_club_id
     AND b.transfer_date > a.transfer_date
     AND b.transfer_date <= a.transfer_date + INTERVAL 750 DAY
    WHERE a.transfer_date >= DATE '2017-07-01'""")

show("Valorisation disponible dans les 12 mois avant le transfert", BASE + """
    , flags AS (
        SELECT b.*,
               EXISTS (SELECT 1 FROM player_valuations v
                       WHERE v.player_id = b.player_id
                         AND v.date <= b.transfer_date
                         AND v.date >= b.transfer_date - INTERVAL 365 DAY) AS has_val
        FROM base b)
    SELECT count(*) AS n,
           sum(has_val::INT) AS n_with_valuation_12m,
           round(100.0 * sum(has_val::INT) / count(*), 1) AS pct
    FROM flags""")

show("Apparitions dans les 12 mois avant le transfert", BASE + """
    , flags AS (
        SELECT b.*,
               EXISTS (SELECT 1 FROM appearances a
                       WHERE a.player_id = b.player_id
                         AND a.date <= b.transfer_date
                         AND a.date >= b.transfer_date - INTERVAL 365 DAY) AS has_app
        FROM base b)
    SELECT count(*) AS n,
           sum(has_app::INT) AS n_with_appearances_12m,
           round(100.0 * sum(has_app::INT) / count(*), 1) AS pct
    FROM flags""")

show("Championnat du club vendeur (top 12)", BASE + """
    SELECT coalesce(cs.domestic_competition_id, '(vendeur absent de clubs)') AS seller_league,
           count(*) AS n
    FROM base b
    LEFT JOIN clubs cs ON CAST(b.from_club_id AS VARCHAR) = cs.club_id
    GROUP BY 1 ORDER BY n DESC LIMIT 12""")

with open("check_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Terminé : résultats dans check_output.txt")
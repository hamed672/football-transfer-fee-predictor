import duckdb

con = duckdb.connect("data/transfermarkt-datasets.duckdb", read_only=True)
lines = []


def show(title, sql):
    lines.append(f"\n=== {title} ===")
    df = con.sql(sql).df()
    lines.append(df.to_string(index=False))


show("TABLES", "SHOW TABLES")

for table in ["transfers", "clubs", "player_valuations", "players", "competitions"]:
    show(f"DESCRIBE {table}", f"DESCRIBE {table}")

show(
    "VOLUME : acheteur Top 5, depuis 2017-07-01",
    """
    SELECT
        year(t.transfer_date)                       AS year,
        count(*)                                    AS n_transfers,
        count(*) FILTER (WHERE t.transfer_fee > 0)  AS n_with_fee
    FROM transfers t
    JOIN clubs c ON t.to_club_id = c.club_id
    WHERE c.domestic_competition_id IN ('GB1','ES1','IT1','L1','FR1')
      AND t.transfer_date >= DATE '2017-07-01'
    GROUP BY 1
    ORDER BY 1
    """,
)

show(
    "CODES COMPETITIONS",
    """
    SELECT competition_id, name
    FROM competitions
    WHERE competition_id IN ('GB1','ES1','IT1','L1','FR1')
    """,
)

with open("explore_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Terminé : résultats écrits dans explore_output.txt")
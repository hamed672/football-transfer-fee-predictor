import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from app_features import build_frame, predict_with_interval  # noqa: E402

st.set_page_config(page_title="Estimation de transfert", page_icon="⚽", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "final_model.joblib")


bundle = load_bundle()
cats, info = bundle["cats"], bundle["info"]

LABELS_FR = {
    "log_mv": "Valeur marchande", "log_mv_max_before": "Valeur maximale historique",
    "mv_over_max": "Valeur actuelle par rapport au maximum",
    "log_mv_change_12m": "Évolution de la valeur sur 12 mois",
    "days_since_val": "Fraîcheur de la valorisation",
    "n_valuations_before": "Historique de valorisations",
    "mv_share_buyer": "Poids du joueur dans l'effectif acheteur",
    "log_buyer_squad_value": "Valeur de l'effectif acheteur",
    "buyer_squad_n": "Taille de l'effectif acheteur", "buyer_comp": "Championnat acheteur",
    "log_seller_squad_excl": "Valeur de l'effectif vendeur",
    "seller_squad_n": "Taille de l'effectif vendeur", "seller_comp": "Championnat vendeur",
    "seller_is_top5": "Vendeur du Top 5", "log_squad_ratio": "Écart de niveau acheteur / vendeur",
    "years_at_seller": "Ancienneté chez le vendeur (proxy du contrat)",
    "has_tenure": "Ancienneté chez le vendeur (proxy du contrat)",
    "tenure_bin": "Ancienneté chez le vendeur (proxy du contrat)",
    "age_at_transfer": "Âge", "height_in_cm": "Taille", "position": "Poste",
    "sub_position": "Poste détaillé", "foot": "Pied fort", "nationality_grp": "Nationalité",
    "games_12m": "Statistiques de jeu (12 mois)", "minutes_12m": "Statistiques de jeu (12 mois)",
    "minutes_6m": "Statistiques de jeu (12 mois)", "goals_p90": "Statistiques de jeu (12 mois)",
    "assists_p90": "Statistiques de jeu (12 mois)", "cards_p90": "Statistiques de jeu (12 mois)",
    "top5_minutes_share": "Statistiques de jeu (12 mois)",
    "has_stats_12m": "Statistiques de jeu (12 mois)",
    "n_prev_transfers": "Historique de transferts", "has_prev_fee": "Historique de transferts",
    "log_last_fee_prev": "Historique de transferts", "window": "Période du transfert",
}


def pick(label, key, default=None, help=None):
    opts = list(cats[key])
    return st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, help=help)


st.title("⚽ Estimation de la valeur de transfert")
st.caption("Transferts payants vers un club du Top 5 européen (Premier League, Liga, Serie A, "
           "Bundesliga, Ligue 1). Renseigne le joueur, le club vendeur et le club acheteur.")

with st.form("transfer_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Joueur")
        age = st.number_input("Âge au moment du transfert", 15.0, 45.0, 24.0, 0.5)
        position = pick("Poste", "position", "Attack")
        sub_position = pick("Poste détaillé", "sub_position", "Centre-Forward")
        foot = pick("Pied fort", "foot", "right")
        nationality = pick("Nationalité (groupée)", "nationality_grp", "OTHER",
                           help="OTHER = nationalité peu fréquente dans la base d'entraînement.")
        mv = st.number_input("Valeur marchande JUSTE AVANT le transfert (M€)", 0.05, 300.0, 20.0, 0.5,
                             help="Valeur Transfermarkt datée d'avant le transfert (historique de "
                                  "valeur), pas la valeur actuelle : elle est souvent révisée après "
                                  "un transfert.")
        mv_max = st.number_input("Valeur maximale atteinte AVANT le transfert (M€)", 0.05, 300.0, 20.0, 0.5)
        mv12 = st.number_input("Valeur marchande 12 mois avant le transfert (M€, 0 = inconnue)",0.0, 300.0, 0.0, 0.5)
        
        last_fee = st.number_input("Dernier transfert payant antérieur (M€, 0 = aucun)",
                                   0.0, 300.0, 0.0, 0.5)

    with c2:
        st.subheader("Clubs")
        seller_comp = pick("Championnat du club vendeur", "seller_comp", "GB1",
                           help="Codes Transfermarkt : GB1, ES1, IT1, L1, FR1, NL1, BE1, PO1... "
                                "INCONNU si le championnat n'est pas dans la liste.")
        seller_val = st.number_input("Valeur totale de l'effectif vendeur à la date du transfert (M€, joueur inclus)",
                                     0.1, 1500.0, 150.0, 5.0)
        unknown_tenure = st.checkbox("Ancienneté chez le vendeur inconnue")
        years = st.number_input("Années passées au club vendeur", 0.0, 25.0, 2.5, 0.25,
                                help="Indicateur de la durée de contrat restante : le modèle "
                                     "n'a pas accès aux contrats réels.")
        buyer_comp = pick("Championnat du club acheteur", "buyer_comp", "GB1")
        buyer_val = st.number_input("Valeur totale de l'effectif acheteur à la date du transfert (M€)",
                                    1.0, 1500.0, 300.0, 5.0,
                                    help="Valeur d'effectif Transfermarkt du club à cette date.")
        window = pick("Période du transfert", "window", "summer")

    with c3:
        st.subheader("Activité des 12 derniers mois")
        games = st.number_input("Matchs joués", 0, 70, 30, 1)
        minutes = st.number_input("Minutes jouées (12 mois)", 0, 6000, 2200, 50)
        minutes6 = st.number_input("Minutes jouées (6 derniers mois)", 0, 3500, 1100, 50)
        minutes_top5 = st.number_input("Dont minutes en championnat du Top 5", 0, 6000, 0, 50)
        goals = st.number_input("Buts", 0, 80, 8, 1)
        assists = st.number_input("Passes décisives", 0, 60, 5, 1)
        cards = st.number_input("Cartons (jaunes + rouges)", 0, 30, 4, 1)
        with st.expander("Options avancées"):
            height = st.number_input("Taille (cm)", 150, 210, 180, 1)
            n_prev = st.number_input("Nombre de transferts antérieurs", 0, 15, 2, 1)
            days_val = st.number_input("Jours entre la dernière valorisation et le transfert", 0, 1000, 39, 1)
            n_valuations = st.number_input("Nombre de valorisations Transfermarkt du joueur",
                                           0, 80, 13, 1, help="Valeur médiane de la base : 13.")
            buyer_n = st.number_input("Taille de l'effectif acheteur", 10, 100, 36, 1)
            seller_n = st.number_input("Taille de l'effectif vendeur", 10, 100, 31, 1)

    submitted = st.form_submit_button("Estimer le transfert", type="primary")

if submitted:
    M = 1e6
    raw = {
        "age": age, "height_cm": height, "n_prev_transfers": n_prev,
        "position": position, "sub_position": sub_position, "foot": foot,
        "nationality_grp": nationality, "window": window,
        "last_fee_prev": last_fee * M if last_fee > 0 else None,
        "years_at_seller": None if unknown_tenure else years,
        "games_12m": games, "minutes_12m": minutes, "minutes_6m": minutes6,
        "minutes_top5_12m": min(minutes_top5, minutes),
        "goals_12m": goals, "assists_12m": assists, "cards_12m": cards,
        "mv": mv * M, "mv_max": mv_max * M, "mv_12m_ago": mv12 * M if mv12 > 0 else None,
        "days_since_val": days_val, "n_valuations": n_valuations,
        "buyer_squad_value": buyer_val * M, "buyer_squad_n": buyer_n,
        "seller_squad_value": seller_val * M, "seller_squad_n": seller_n,
        "buyer_comp": buyer_comp, "seller_comp": seller_comp,
    }
    if seller_val < mv:
        st.warning("La valeur de l'effectif vendeur est inférieure à celle du joueur : "
                   "vérifie la saisie.")
    if minutes_top5 > minutes:
        st.warning("Minutes en Top 5 supérieures aux minutes totales : valeur ramenée au total.")
    if mv >= 80:
        st.warning("Valeur marchande ≥ 80 M€ : seulement 22 transferts de ce niveau dans la base. "
                   "Sur 14 cas testés hors échantillon, le modèle a eu tendance à sous-estimer "
                   "(environ 25 % en moyenne, résultat fragile) : l'estimation centrale est "
                   "peut-être basse, à lire avec la borne haute de l'intervalle.")
    if buyer_val > 1285:
        st.warning("Valeur de l'effectif acheteur supérieure au maximum de la base "
                   "d'entraînement (≈ 1 285 M€) : le modèle la traite comme ce maximum.")
    if seller_val > 1280:
        st.warning("Valeur de l'effectif vendeur supérieure au maximum de la base "
                   "d'entraînement (≈ 1 280 M€) : le modèle la traite comme ce maximum.")

    X, missing = build_frame(raw, bundle)
    if missing:
        st.error(f"Variables du modèle non fournies par le formulaire : {missing}")
    res = predict_with_interval(bundle, X)

    st.divider()
    a, b, c = st.columns(3)
    a.metric("Estimation du fee", f"{res['fee'] / M:.1f} M€")
    b.metric("Intervalle à 80 %", f"{res['i80'][0] / M:.1f} – {res['i80'][1] / M:.1f} M€")
    c.metric("Par rapport à la valeur marchande", f"× {res['fee'] / (mv * M):.2f}")
    st.caption(f"Intervalle à 90 % : {res['i90'][0] / M:.1f} – {res['i90'][1] / M:.1f} M€ · "
               f"tranche d'estimation : {res['band']}. Environ 80 % des transferts passés se "
               f"situaient dans l'intervalle à 80 % (mesuré hors échantillon).")

    # --- explication ---
    grp = {}
    for col, v in res["contrib"].items():
        lab = LABELS_FR.get(col, col)
        grp[lab] = grp.get(lab, 0.0) + float(v)
    g = pd.Series(grp)
    g = g.reindex(g.abs().sort_values(ascending=False).index)
    effect = ((np.exp(g) - 1) * 100).round(1)

    st.subheader("Pourquoi cette estimation ?")
    st.caption(f"Effet de chaque groupe de facteurs par rapport à un transfert moyen de la base "
               f"(référence : environ {np.expm1(res['base']) / M:.1f} M€). Les effets se "
               f"combinent de façon multiplicative.")
    top = effect.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(top.index, top.values, color=["#2e7d32" if v >= 0 else "#c62828" for v in top.values])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Effet sur l'estimation (%)")
    plt.tight_layout()
    st.pyplot(fig)

    tenure_label = "Ancienneté chez le vendeur (proxy du contrat)"
    if tenure_label in effect.index:
        st.info(f"Effet de l'ancienneté chez le vendeur (proxy de la durée de contrat) : "
                f"{effect[tenure_label]:+.1f} %. Ce critère a un effet réel mais modeste dans "
                f"ce modèle.")
    st.dataframe(effect.rename("Effet (%)").to_frame(), use_container_width=True)

with st.expander("Limites du modèle"):
    st.markdown(f"""
- Entraîné sur **{info['n_train']} transferts payants** vers le Top 5, du {info['date_min']} au
  {info['date_max']}. Le marché évolue : les estimations pour des périodes plus récentes sont
  moins fiables.
- Les montants sont ceux **rapportés** par Transfermarkt (bonus, clauses et paiements différés
  peuvent être inclus ou non).
- **Pas de données de contrat réelles** : seule l'ancienneté chez le club vendeur sert de proxy.
- L'erreur typique reste de l'ordre de 30 %, et l'estimation est moins précise pour les très
  gros transferts (40 M€ et plus). L'intervalle d'incertitude fait partie du résultat.
- Ne mesure ni l'image de marque, ni la négociation, ni le contexte financier des clubs.
""")
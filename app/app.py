import sys
import textwrap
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


GREEN, SLATE, CYAN, RED = "#107C41", "#1E293B", "#0284C7", "#C2410C"
M = 1e6

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
/* libellés : hauteur fixe, alignés en bas -> tous les champs démarrent à la même ligne */
[data-testid="stWidgetLabel"] {min-height: 2.5rem; align-items: flex-end;}
[data-testid="stWidgetLabel"] p {font-size: 0.86rem; line-height: 1.25; text-align: left;}
/* champs de même hauteur, texte saisi aligné à gauche */
[data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] {
    text-align: left;}
[data-testid="stForm"] {border: 1px solid rgba(100,116,139,.35); border-radius: 12px;
    padding: 1.4rem 1.4rem 1rem 1.4rem;}
[data-testid="stForm"] h3 {font-size: 1.1rem; padding-bottom: .4rem; margin-bottom: .6rem;
    border-bottom: 2px solid #107C41;}
[data-testid="stMetric"] {background: rgba(16,124,65,.06); border: 1px solid rgba(100,116,139,.25);
    border-left: 4px solid #107C41; border-radius: 10px; padding: .8rem 1rem;}
[data-testid="stMetricLabel"] p {font-size: .85rem; text-align: left;}
</style>
""", unsafe_allow_html=True)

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


def style_axes(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=SLATE, length=0)
    ax.set_axisbelow(True)


def effects_chart(effect):
    top = effect.head(10)[::-1]
    names = [textwrap.fill(n, 30) for n in top.index]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(top) + 1.2))
    bars = ax.barh(names, top.values, height=0.6,
                   color=[GREEN if v >= 0 else RED for v in top.values])
    ax.bar_label(bars, labels=[f"{v:+.0f} %" for v in top.values], padding=4,
                 fontsize=9, color=SLATE, fontweight="bold")
    ax.axvline(0, color=SLATE, lw=1)
    ax.xaxis.grid(True, color="#E2E8F0")
    ax.margins(x=0.18)
    ax.set_xlabel("Effet sur l'estimation (%)", color=SLATE, fontsize=9)
    ax.tick_params(axis="y", labelsize=9)
    style_axes(ax)
    fig.tight_layout()
    return fig


def interval_chart(res, mv_eur):
    fee, (lo80, hi80), (lo90, hi90) = res["fee"] / M, [x / M for x in res["i80"]], \
        [x / M for x in res["i90"]]
    fig, ax = plt.subplots(figsize=(8, 2.3))
    ax.barh(0, hi90 - lo90, left=lo90, height=0.32, color="#BFDCCB", label="Intervalle à 90 %")
    ax.barh(0, hi80 - lo80, left=lo80, height=0.32, color=GREEN, alpha=0.75,
            label="Intervalle à 80 %")
    ax.plot([fee, fee], [-0.28, 0.28], color=SLATE, lw=3, label="Estimation")
    ax.plot([mv_eur / M, mv_eur / M], [-0.28, 0.28], color=CYAN, lw=2, ls="--",
            label="Valeur marchande")
    ax.annotate(f"{fee:.1f} M€", (fee, 0.30), ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=SLATE)
    ax.set_xlim(max(0, min(lo90, mv_eur / M) * 0.9), max(hi90, mv_eur / M) * 1.08)
    ax.set_ylim(-0.5, 0.7)
    ax.set_yticks([])
    ax.xaxis.grid(True, color="#E2E8F0")
    ax.set_xlabel("Montant (M€)", color=SLATE, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=4, frameon=False, fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    return fig


st.title("⚽ Estimation de la valeur de transfert")
st.caption("Transferts payants vers un club du Top 5 européen (Premier League, Liga, Serie A, "
           "Bundesliga, Ligue 1). Renseigne le joueur, le club vendeur et le club acheteur.")

with st.form("transfer_form"):
    # Une ligne = trois champs : toutes les lignes sont alignées d'une colonne à l'autre.
    h1, h2, h3 = st.columns(3)
    h1.subheader("Joueur")
    h2.subheader("Clubs")
    h3.subheader("Activité des 12 derniers mois")

    r = st.columns(3)
    age = r[0].number_input("Âge au moment du transfert", 15.0, 45.0, 24.0, 0.5)
    with r[1]:
        seller_comp = pick("Championnat du club vendeur", "seller_comp", "GB1",
                           help="Codes Transfermarkt : GB1, ES1, IT1, L1, FR1, NL1, BE1, PO1... "
                                "INCONNU si le championnat n'est pas dans la liste.")
    games = r[2].number_input("Matchs joués", 0, 70, 30, 1)

    r = st.columns(3)
    with r[0]:
        position = pick("Poste", "position", "Attack")
    seller_val = r[1].number_input("Valeur de l'effectif vendeur (M€, joueur inclus)",
                                   0.1, 1500.0, 150.0, 5.0,
                                   help="Valeur d'effectif Transfermarkt du club vendeur à la "
                                        "date du transfert.")
    minutes = r[2].number_input("Minutes jouées (12 mois)", 0, 6000, 2200, 50)

    r = st.columns(3)
    with r[0]:
        sub_position = pick("Poste détaillé", "sub_position", "Centre-Forward")
    years = r[1].number_input("Années passées au club vendeur", 0.0, 25.0, 2.5, 0.25,
                              help="Indicateur de la durée de contrat restante : le modèle "
                                   "n'a pas accès aux contrats réels.")
    minutes6 = r[2].number_input("Minutes jouées (6 derniers mois)", 0, 3500, 1100, 50)

    r = st.columns(3)
    with r[0]:
        foot = pick("Pied fort", "foot", "right")
    with r[1]:
        buyer_comp = pick("Championnat du club acheteur", "buyer_comp", "GB1")
    minutes_top5 = r[2].number_input("Dont minutes en championnat du Top 5", 0, 6000, 0, 50)

    r = st.columns(3)
    with r[0]:
        nationality = pick("Nationalité (groupée)", "nationality_grp", "OTHER",
                           help="OTHER = nationalité peu fréquente dans la base d'entraînement.")
    buyer_val = r[1].number_input("Valeur de l'effectif acheteur (M€)", 1.0, 1500.0, 300.0, 5.0,
                                  help="Valeur d'effectif Transfermarkt du club à la date du "
                                       "transfert.")
    goals = r[2].number_input("Buts", 0, 80, 8, 1)

    r = st.columns(3)
    mv = r[0].number_input("Valeur marchande JUSTE AVANT le transfert (M€)", 0.05, 300.0, 20.0, 0.5,
                           help="Valeur Transfermarkt datée d'avant le transfert (historique de "
                                "valeur), pas la valeur actuelle : elle est souvent révisée après "
                                "un transfert.")
    with r[1]:
        window = pick("Période du transfert", "window", "summer")
    assists = r[2].number_input("Passes décisives", 0, 60, 5, 1)

    r = st.columns(3)
    mv_max = r[0].number_input("Valeur maximale atteinte AVANT le transfert (M€)",
                               0.05, 300.0, 20.0, 0.5)
    last_fee = r[1].number_input("Dernier transfert payant antérieur (M€, 0 = aucun)",
                                 0.0, 300.0, 0.0, 0.5)
    cards = r[2].number_input("Cartons (jaunes + rouges)", 0, 30, 4, 1)

    r = st.columns(3)
    mv12 = r[0].number_input("Valeur marchande 12 mois avant le transfert (M€, 0 = inconnue)",
                             0.0, 300.0, 0.0, 0.5)

    with st.expander("Options avancées"):
        r = st.columns(3)
        height = r[0].number_input("Taille (cm)", 150, 210, 180, 1)
        n_prev = r[1].number_input("Nombre de transferts antérieurs", 0, 15, 2, 1)
        days_val = r[2].number_input("Jours entre la dernière valorisation et le transfert",
                                     0, 1000, 39, 1)
        r = st.columns(3)
        n_valuations = r[0].number_input("Nombre de valorisations Transfermarkt du joueur",
                                         0, 80, 13, 1, help="Valeur médiane de la base : 13.")
        buyer_n = r[1].number_input("Taille de l'effectif acheteur", 10, 100, 36, 1)
        seller_n = r[2].number_input("Taille de l'effectif vendeur", 10, 100, 31, 1)

    submitted = st.form_submit_button("Estimer le transfert", type="primary")

if submitted:
    raw = {
        "age": age, "height_cm": height, "n_prev_transfers": n_prev,
        "position": position, "sub_position": sub_position, "foot": foot,
        "nationality_grp": nationality, "window": window,
        "last_fee_prev": last_fee * M if last_fee > 0 else None,
        "years_at_seller": years,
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

    st.subheader("Où se situe l'estimation ?")
    fig_i = interval_chart(res, mv * M)
    st.pyplot(fig_i)
    plt.close(fig_i)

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
    fig = effects_chart(effect)
    st.pyplot(fig)
    plt.close(fig)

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
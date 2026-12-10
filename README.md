# Estimation du montant de transfert (Top 5 européen, 2017-2026)
![Application](docs/capture.png)
Modèle de machine learning qui estime le montant d'un transfert payant vers un club de
Premier League, Liga, Serie A, Bundesliga ou Ligue 1, avec un intervalle d'incertitude et
une explication des facteurs. Application web Streamlit incluse. Projet personnel, non
affilié à Transfermarkt.

## Résultats principaux

Test temporel : 1 048 transferts, juillet 2024 à février 2026, jamais vus à l'entraînement.

| | Baseline : fee = valeur marchande | Modèle (LightGBM) |
|---|---|---|
| RMSE sur log(1+fee) [IC95 bootstrap] | 0,735 [0,687 ; 0,780] | **0,542 [0,505 ; 0,576]** |
| MAE | 4,38 M€ | **3,85 M€** |
| Erreur relative médiane | 33 % | **29 %** |
| R² (en log) | 0,604 | **0,785** |

- **Gain stable dans le temps** : en validation glissante (chaque période prédite par un
  modèle entraîné sur le passé), le RMSE baisse de 16 % à 27 % selon l'année (2020-2025) et
  de 25 % au total (0,568 contre 0,761, 2 669 transferts).
- **Intervalles d'incertitude** : calibrés par tranche de prix avant juillet 2024, vérifiés
  après : couverture mesurée de 84 % pour l'intervalle à 80 % et de 92 % pour celui à 90 %.
- **Sans la valeur marchande** (jeu de variables B), le modèle ne bat pas la baseline en
  erreur absolue (MAE supérieure de 0,7 M€, IC95 [0,30 ; 1,11]).
- **L'algorithme importe peu** : LightGBM n'est pas distinguable de Ridge ni du Random Forest
  en mode résidu ; le gain vient surtout des variables (historique de valeur, club acheteur,
  profil).

## Données

Dataset public `dcaribou/transfermarkt-datasets` (licence CC0), issu de Transfermarkt :
https://github.com/dcaribou/transfermarkt-datasets

3 716 transferts payants (au moins 500 000 €) vers le Top 5, du 2017-07-01 au 2026-02-02.
Exclus : prêts probables (aller-retour du joueur sous 750 jours) et transferts sans valeur
marchande disponible. Un club acheteur est classé « Top 5 » s'il joue un match de ce
championnat dans les 200 jours suivant le transfert.

## Méthode

- **Cible** : log(1 + montant du transfert).
- **Variables** : profil, valeur marchande et son historique, statistiques de jeu sur
  12 mois, valeur des effectifs acheteur et vendeur reconstruite à la date du transfert,
  historique de transferts. Toutes calculées **strictement avant la date du transfert**
  (contrôles automatiques de fuite de données).
- **Découpage temporel** : entraînement avant 07/2023 (2 156), validation 07/2023-06/2024
  (512), test à partir de 07/2024 (1 048). Les hyperparamètres sont choisis sur la validation ;
  le test n'est lu qu'une fois.
- **Durée de contrat** : absente des données (seul le contrat actuel est disponible, donc
  postérieur au transfert). Proxy : ancienneté chez le club vendeur, en tranches. Effet isolé
  mesuré dans le modèle : le rapport fee / valeur passe de 1,22 (1,5 an d'ancienneté) à 1,06
  (6 ans), soit environ −13 %. Retirer ce groupe de variables dégrade le modèle de 0,6 %.

## Limites

- Montants **rapportés** par Transfermarkt (bonus et paiements différés possibles).
- Pas de contrats réels, de salaires, de blessures, ni de données après février 2026.
- Erreur typique d'environ 30 % ; moins précis pour les très gros transferts.
- Valeurs marchandes ≥ 80 M€ : 22 transferts seulement dans la base ; sur 14 cas testés hors
  échantillon, le modèle a eu tendance à sous-estimer (environ 25 % en moyenne, résultat
  fragile).
- Les contrats arrivant à échéance ne sont pas détectables : un joueur à 75 M€ de valeur
  vendu 10 M€ (Liverpool vers Real Madrid, 2025) est estimé à 62 M€.
- Les variables doivent être saisies **à la date du transfert** (valeur marchande d'avant le
  transfert, pas la valeur actuelle, souvent révisée ensuite).
- Ne mesure ni l'image de marque, ni la négociation, ni le contexte financier des clubs.
- L'ancienneté chez le club vendeur doit toujours être renseignée dans l'application ; le
  modèle gère le cas « inconnue », mais le formulaire ne le propose plus.

## Cas d'étude : Ayyoub Bouaddi (Lille vers Manchester City, août 2026)

Transfert postérieur aux données d'entraînement. Cas isolé, choisi après connaissance du
montant : il illustre le modèle, il ne le valide pas.

- **Entrées** (valeurs d'avant le transfert) : 18 ans, milieu défensif ; valeur marchande
  80 M€ [source : historique Transfermarkt] et 30 M€ douze mois avant ; 42 matchs et
  3 154 minutes sur 12 mois ; ancienneté chez le vendeur 2 ans [source : historique Transfermarkt] ; valeur
  d'effectif Lille 295 M€ et Manchester City 1 430 M€ [source : historique Transfermarkt ; la seconde dépasse
  la plage d'entraînement, maximum d'environ 1 285 M€].
- **Estimation** : 74,0 M€, intervalle à 80 % de 44,5 à 110,7 M€.
- **Montant rapporté** : 95 M€ fixes + 5 M€ de bonus (presse, non officiel).
- **Résultat** : le montant est dans l'intervalle ; l'estimation centrale est inférieure de
  22 % au montant fixe.
- **Lecture** : le rapport estimation / valeur (× 0,92) correspond au rapport médian
  historique des transferts de valeur ≥ 80 M€ (× 0,92, n = 14) ; le prix payé (× 1,19) est
  au-dessus. Le modèle ignore la prime « record pour un adolescent », la Coupe du monde 2026
  et la négociation.

## Reproduire

```bash
pip install -r requirements.txt
curl -LO https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb
# placer le fichier dans data/, puis :
python src/build_base.py
python src/build_features.py
python src/make_dataset.py
python src/train_models.py
python src/evaluate.py
python src/make_final_model.py
python tests/test_app_features.py
streamlit run app/app.py
```
Les scripts d'entraînement utilisent d'autres bibliothèques (SHAP, DuckDB, Jupyter) listées
dans `requirements-dev.txt`. L'application seule n'a besoin que de `app/`, `src/app_features.py`
et `models/final_model.joblib`.
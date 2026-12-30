import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

dossier = Path(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample")
numeriques = [
    "MOIS", "JOUR_SEMAINE", "WEEKEND", "HEURE_DEPART", "HEURE_ARRIVEE",
    "HEURE_POINTE", "FERIE", "PERIODE_FERIEE", "CRS_DEP_TIME_MIN", "CRS_ARR_TIME_MIN",
    "DISTANCE", "CRS_ELAPSED_TIME", "VITESSE_PREVUE", "MEME_ETAT",
    "ORIGINE_HUB", "DEST_HUB", "TRAFIC_ORIGINE", "TRAFIC_DEST",
]
faibles = ["AIRLINE_CODE", "SAISON", "PERIODE_JOURNEE", "CATEGORIE_DISTANCE"]
fortes = ["ETAT_ORIGINE", "ETAT_DEST", "ORIGIN", "DEST", "ROUTE"]
colonnes_brutes = numeriques + faibles + fortes

lecture = ["FL_DATE"] + colonnes_brutes + ["RETARD_15", "ARR_DELAY"]
train = pd.read_parquet(dossier / "flights_train.parquet", columns=lecture)
test = pd.read_parquet(dossier / "flights_test.parquet", columns=lecture)

print("Train :", train.shape, "| Test :", test.shape)
print("Variables numériques :", len(numeriques), "| catégorielles :", len(faibles + fortes))

for nom, d in [("train", train), ("test", test)]:
    manquantes = int(d.isna().sum().sum())
    doublons = int(d.duplicated().sum())      # peut prendre une minute
    aligne = bool(((d["ARR_DELAY"] > 15).astype(int) == d["RETARD_15"]).all())
    print(f"{nom} : valeurs manquantes = {manquantes} | doublons = {doublons} | "
          f"ARR_DELAY cohérent avec RETARD_15 = {aligne}")
    assert manquantes == 0 and aligne
    assert d["FL_DATE"].is_monotonic_increasing, f"{nom} n'est pas trié par date"

assert train["FL_DATE"].max() < test["FL_DATE"].min(), "Le test doit être postérieur au train"
print("Période train :", train["FL_DATE"].min().date(), "→", train["FL_DATE"].max().date())
print("Période test  :", test["FL_DATE"].min().date(), "→", test["FL_DATE"].max().date())

# Vérification des fichiers X et y produits par flights_features.ipynb (alignement ligne par ligne)
def nom_colonne(X, fin):
    return next(c for c in X.columns if c.split("__")[-1] == fin)

for nom, d in [("train", train), ("test", test)]:
    fx, fy = dossier / f"X_{nom}.parquet", dossier / f"y_{nom}.parquet"
    if not (fx.exists() and fy.exists()):
        print(f"X_{nom}.parquet ou y_{nom}.parquet absent : vérification ignorée")
        continue
    X_old, y_old = pd.read_parquet(fx), pd.read_parquet(fy)
    assert len(X_old) == len(y_old) == len(d), f"{nom} : nombre de lignes différent"
    assert (X_old[nom_colonne(X_old, "MOIS")].to_numpy() == d["MOIS"].to_numpy()).all()
    assert np.allclose(X_old[nom_colonne(X_old, "DISTANCE")].to_numpy(), d["DISTANCE"].to_numpy())
    assert (y_old["RETARD_15"].to_numpy() == d["RETARD_15"].to_numpy()).all()
    print(f"{nom} : X, y et flights_{nom}.parquet sont alignés ligne par ligne")
    del X_old, y_old
  y_train = train["ARR_DELAY"]
y_test = test["ARR_DELAY"]

y_fit = y_train.copy()          # aucune limitation des valeurs extrêmes

print(y_train.describe().round(1))
print("Retards de plus de 60 min :", round((y_train > 60).mean() * 100, 1), "% du train")
interactions = ["ORIGIN_HEURE", "ORIGIN_MOIS", "DEST_HEURE", "AIRLINE_HEURE"]

def ajouter_interactions(d):
    d = d.copy()
    d["ORIGIN_HEURE"] = d["ORIGIN"].astype(str) + "_" + d["HEURE_DEPART"].astype(str)
    d["ORIGIN_MOIS"] = d["ORIGIN"].astype(str) + "_" + d["MOIS"].astype(str)
    d["DEST_HEURE"] = d["DEST"].astype(str) + "_" + d["HEURE_ARRIVEE"].astype(str)
    d["AIRLINE_HEURE"] = d["AIRLINE_CODE"].astype(str) + "_" + d["HEURE_DEPART"].astype(str)
    return d

# Target Encoding pour cible continue : chaque catégorie est remplacée par son retard moyen
# (calcul avec validation croisée interne). Ajusté plus tard sur le train seulement.
prepro = ColumnTransformer(
    [("faibles", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), faibles),
     ("fortes", TargetEncoder(target_type="continuous", smooth="auto", cv=5),
      fortes + interactions)],
    remainder="passthrough",
)

def scores(y_vrai, y_pred, nom):
    mse = mean_squared_error(y_vrai, y_pred)
    return {"Modèle": nom,
            "MAE": round(mean_absolute_error(y_vrai, y_pred), 2),
            "MSE": round(mse, 1),
            "RMSE": round(float(np.sqrt(mse)), 2),
            "R2": round(r2_score(y_vrai, y_pred), 4)}
M_LISSAGE = 20
prior = float(y_train.mean())
prior_taux = float((y_train > 15).mean())

def historique(cle, nom):
    t = train[[cle, "FL_DATE"]].copy()
    t["ARR_DELAY"] = y_train.astype("float64")
    t["RETARD"] = (t["ARR_DELAY"] > 15).astype(int)

    jour = (t.groupby([cle, "FL_DATE"])
              .agg(s=("ARR_DELAY", "sum"), n=("ARR_DELAY", "size"), l=("RETARD", "sum"))
              .reset_index().sort_values([cle, "FL_DATE"]))
    cum = jour.groupby(cle)[["s", "n", "l"]].cumsum()
    jour["hs"] = cum["s"] - jour["s"]      # somme des retards avant ce jour
    jour["hn"] = cum["n"] - jour["n"]      # nombre de vols avant ce jour
    jour["hl"] = cum["l"] - jour["l"]      # nombre de vols en retard avant ce jour

    def lisser(hs, hn, hl):
        return ((hs + M_LISSAGE * prior) / (hn + M_LISSAGE),
                (hl + M_LISSAGE * prior_taux) / (hn + M_LISSAGE))

    a = train[[cle, "FL_DATE"]].merge(jour[[cle, "FL_DATE", "hs", "hn", "hl"]],
                                      on=[cle, "FL_DATE"], how="left")
    assert len(a) == len(train)
    moy, taux = lisser(a["hs"], a["hn"], a["hl"])
    train[f"{nom}_RETARD_MOYEN"] = moy.to_numpy()
    train[f"{nom}_TAUX_RETARD"] = taux.to_numpy()

    tot = jour.groupby(cle)[["s", "n", "l"]].sum()
    b = test[[cle]].join(tot, on=cle)[["s", "n", "l"]].fillna(0)
    moy, taux = lisser(b["s"], b["n"], b["l"])
    test[f"{nom}_RETARD_MOYEN"] = moy.to_numpy()
    test[f"{nom}_TAUX_RETARD"] = taux.to_numpy()

    moy_t, taux_t = lisser(tot["s"], tot["n"], tot["l"])
    return {k: (float(x), float(y)) for k, x, y in zip(tot.index, moy_t, taux_t)}

tables_hist = {}
for cle, nom in [("AIRLINE_CODE", "HIST_CIE"), ("ORIGIN", "HIST_AEROPORT"), ("ROUTE", "HIST_TRAJET")]:
    tables_hist[nom] = historique(cle, nom)

colonnes_hist = [f"{n}_{s}" for n in tables_hist for s in ("RETARD_MOYEN", "TAUX_RETARD")]

# Contrôle anti-fuite : le premier jour n'a aucun vol précédent, donc la valeur de départ
premier = train["FL_DATE"] == train["FL_DATE"].min()
assert np.allclose(train.loc[premier, "HIST_CIE_RETARD_MOYEN"], prior)
assert np.allclose(train.loc[premier, "HIST_TRAJET_TAUX_RETARD"], prior_taux)
print("Variables historiques créées :", colonnes_hist)
print(test[colonnes_hist].describe().round(3).loc[["mean", "min", "max"]])
colonnes_modele = numeriques + colonnes_hist + faibles + fortes + interactions

X_train = ajouter_interactions(train[colonnes_brutes + colonnes_hist])[colonnes_modele]
X_test = ajouter_interactions(test[colonnes_brutes + colonnes_hist])[colonnes_modele]

assert list(X_train.columns) == list(X_test.columns)
assert len(X_train) == len(y_fit) and len(X_test) == len(y_test)
assert not {"ARR_DELAY", "RETARD_15"} & set(X_train.columns), "La cible est dans les variables !"
assert X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0

# Encodage ajusté sur le train uniquement, puis appliqué au test
t0 = time.time()
Xtr = prepro.fit_transform(X_train, y_fit)
Xte = prepro.transform(X_test)
y_np = y_fit.to_numpy()
print("Encodage :", round((time.time() - t0) / 60, 1), "min | formes :", Xtr.shape, Xte.shape)
assert not np.isnan(Xtr).any() and not np.isnan(Xte).any()
# Le Random Forest est entraîné sur un échantillon (ordre chronologique conservé)
# pour garder un temps de calcul raisonnable.
N_RF = 500_000
rng = np.random.default_rng(42)
idx_rf = np.sort(rng.choice(len(Xtr), size=min(N_RF, len(Xtr)), replace=False))

hgb_params = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100,
                  early_stopping=True, n_iter_no_change=15, random_state=42)

estimateurs = {
    "Régression linéaire": make_pipeline(StandardScaler(), LinearRegression()),
    "Arbre de décision": DecisionTreeRegressor(max_depth=12, min_samples_leaf=100, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=50,
                                           max_features=0.5, n_jobs=-1, random_state=42),
    "Gradient Boosting (erreur quadratique)": HistGradientBoostingRegressor(loss="squared_error", **hgb_params),
    "Gradient Boosting (erreur absolue)": HistGradientBoostingRegressor(loss="absolute_error", **hgb_params),
}
echantillon = {"Random Forest": idx_rf}      # les autres utilisent tout le train

baseline = DummyRegressor(strategy="median").fit(Xtr, y_np)
predictions = {"Baseline (médiane)": baseline.predict(Xte)}

for nom, est in estimateurs.items():
    t0 = time.time()
    idx = echantillon.get(nom)
    est.fit(Xtr if idx is None else Xtr[idx], y_np if idx is None else y_np[idx])
    predictions[nom] = est.predict(Xte)
    print(f"{nom} : {(time.time() - t0) / 60:.1f} min")
tableau = pd.DataFrame([scores(y_test, p, nom) for nom, p in predictions.items()])
tableau
critere = "RMSE"      # ou "MAE" : critère utilisé pour choisir le meilleur modèle

modeles_seuls = tableau[tableau["Modèle"] != "Baseline (médiane)"]
meilleur = modeles_seuls.loc[modeles_seuls[critere].idxmin(), "Modèle"]

print("Classement selon", critere)
print(tableau.sort_values(critere).to_string(index=False))
print("\nMeilleur selon la MAE :", modeles_seuls.loc[modeles_seuls["MAE"].idxmin(), "Modèle"])
print("Meilleur selon la RMSE :", modeles_seuls.loc[modeles_seuls["RMSE"].idxmin(), "Modèle"])
print("Modèle retenu :", meilleur)

def erreurs_par_tranche(pred):
    d = pd.DataFrame({"reel": y_test.to_numpy(), "predit": pred})
    d["erreur"] = d["reel"] - d["predit"]
    d["tranche"] = pd.cut(d["reel"], bins=[-np.inf, 15, 60, np.inf],
                          labels=["15 min ou moins", "15 à 60 min", "Plus de 60 min"])
    return d.groupby("tranche", observed=True).agg(
        nb_vols=("reel", "size"), reel_moyen=("reel", "mean"), predit_moyen=("predit", "mean"),
        MAE=("erreur", lambda e: e.abs().mean()), erreur_moyenne=("erreur", "mean")).round(2)

erreurs_par_tranche(predictions[meilleur])
scoring = "neg_root_mean_squared_error" if critere == "RMSE" else "neg_mean_absolute_error"

grilles = {
    "Arbre de décision": {"max_depth": [8, 12, 16], "min_samples_leaf": [50, 100, 300]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [15, 20],
                      "min_samples_leaf": [20, 50], "max_features": [0.3, 0.5]},
    "Gradient Boosting (erreur quadratique)": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63],
                                               "min_samples_leaf": [50, 200], "l2_regularization": [0.0, 1.0],
                                               "max_iter": [200, 400]},
}
grilles["Gradient Boosting (erreur absolue)"] = grilles["Gradient Boosting (erreur quadratique)"]

modele_final = estimateurs[meilleur]
if meilleur in grilles:
    idx_rech = np.sort(rng.choice(len(Xtr), size=min(300_000, len(Xtr)), replace=False))
    recherche = RandomizedSearchCV(clone(estimateurs[meilleur]), grilles[meilleur], n_iter=6,
                                   cv=TimeSeriesSplit(n_splits=3), scoring=scoring,
                                   random_state=42, verbose=2)
    recherche.fit(Xtr[idx_rech], y_np[idx_rech])
    print("Meilleurs paramètres :", recherche.best_params_)

    modele_final = clone(estimateurs[meilleur]).set_params(**recherche.best_params_)
    idx = echantillon.get(meilleur)
    modele_final.fit(Xtr if idx is None else Xtr[idx], y_np if idx is None else y_np[idx])
else:
    print("Ce modèle n'a pas d'hyperparamètre à régler.")

pred_final = modele_final.predict(Xte)
comparaison = pd.DataFrame([scores(y_test, predictions[meilleur], f"{meilleur} (avant)"),
                            scores(y_test, pred_final, f"{meilleur} (optimisé)")])
comparaison
# Stabilité : mêmes métriques sur chaque trimestre du test
d = pd.DataFrame({"trimestre": test["FL_DATE"].dt.to_period("Q").astype(str).to_numpy(),
                  "reel": y_test.to_numpy(), "predit": pred_final,
                  "base": predictions["Baseline (médiane)"]})
lignes = []
for trimestre, g in d.groupby("trimestre"):
    lignes.append({
        "trimestre": trimestre,
        "nb_vols": len(g),
        "MAE": mean_absolute_error(g["reel"], g["predit"]),
        "MAE baseline": mean_absolute_error(g["reel"], g["base"]),
        "RMSE": float(np.sqrt(mean_squared_error(g["reel"], g["predit"]))),
        "RMSE baseline": float(np.sqrt(mean_squared_error(g["reel"], g["base"]))),
    })
stabilite = pd.DataFrame(lignes).set_index("trimestre").round(2)
print(stabilite)

# Variables utiles : hausse de l'erreur quand une variable est mélangée
pipe_final = Pipeline([("prepro", prepro), ("modele", modele_final)])
ech = np.random.default_rng(0).choice(len(X_test), size=min(20_000, len(X_test)), replace=False)
perm = permutation_importance(pipe_final, X_test.iloc[ech], y_test.iloc[ech], scoring=scoring,
                              n_repeats=3, random_state=42, n_jobs=-1)
importance = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
print(importance.head(15).round(4))
print("Variables historiques parmi les 15 premières :",
      [c for c in importance.head(15).index if c in colonnes_hist])
resultats_finaux = pd.concat([tableau, comparaison.iloc[[1]]], ignore_index=True)
resultats_finaux.to_csv(dossier / "resultats_regression_finale.csv", index=False)

df_eval = pd.DataFrame({"date": test["FL_DATE"].to_numpy(), "reel": y_test.to_numpy(), "predit": pred_final})
df_eval["erreur"] = df_eval["reel"] - df_eval["predit"]
ech_g = df_eval.sample(min(20_000, len(df_eval)), random_state=42)

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

ax[0].scatter(ech_g["reel"].clip(-60, 300), ech_g["predit"].clip(-60, 300), s=4, alpha=0.2)
ax[0].plot([-60, 300], [-60, 300], color="red", linestyle="--")
ax[0].set_xlabel("ARR_DELAY réel (min)")
ax[0].set_ylabel("ARR_DELAY prédit (min)")
ax[0].set_title("Réel contre prédit")

ax[1].hist(df_eval["erreur"].clip(-120, 240), bins=120)
ax[1].axvline(0, color="red", linestyle="--")
ax[1].set_xlabel("Erreur : réel moins prédit (min)")
ax[1].set_ylabel("Nombre de vols")
ax[1].set_title("Distribution des erreurs")

mensuel = df_eval.groupby(df_eval["date"].dt.to_period("M"))[["reel", "predit"]].mean()
ax[2].plot(mensuel.index.astype(str), mensuel["reel"], marker="o", label="Réel")
ax[2].plot(mensuel.index.astype(str), mensuel["predit"], marker="o", label="Prédit")
ax[2].set_title("Retard moyen par mois (test)")
ax[2].set_ylabel("Minutes")
ax[2].tick_params(axis="x", rotation=60)
ax[2].legend()

plt.tight_layout()
plt.savefig("fig_regression_finale.png", dpi=150)
plt.show()

print(erreurs_par_tranche(pred_final))
resultats_finaux
joblib.dump({
    "pipeline": pipe_final,
    "tables_hist": tables_hist,
    "prior": prior, "prior_taux": prior_taux, "lissage": M_LISSAGE,
    "colonnes_modele": colonnes_modele,
}, dossier / "modele_regression_final.joblib")
print("Fichier sauvegardé : modele_regression_final.joblib")

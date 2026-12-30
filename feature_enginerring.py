import pandas as pd
import numpy as np
from pathlib import Path
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder
import joblib

dossier = Path(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample")


CIBLE = "RETARD_15"
df = pd.read_parquet(dossier / "flights_clean.parquet")
df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])

# ARR_DELAY sert de cible pour la régression. Elle reste hors des variables du modèle.
if "ARR_DELAY" not in df.columns:
    base = pd.read_parquet(dossier / "flights_base.parquet",
                           columns=["CANCELLED", "DIVERTED", "ARR_DELAY"])
    base = base[(base["CANCELLED"] == 0) & (base["DIVERTED"] == 0)].dropna(subset=["ARR_DELAY"])

    if len(base) != len(df):
        raise ValueError(f"Lignes différentes : clean = {len(df)}, base filtrée = {len(base)}")

    df["ARR_DELAY"] = base["ARR_DELAY"].to_numpy()
    assert ((df["ARR_DELAY"] > 15).astype(int) == df[CIBLE]).all(), "ARR_DELAY mal alignée"

print("Dimensions :", df.shape)
df["MOIS"] = df["FL_DATE"].dt.month
df["JOUR"] = df["FL_DATE"].dt.day
df["JOUR_SEMAINE"] = df["FL_DATE"].dt.dayofweek
df["WEEKEND"] = (df["JOUR_SEMAINE"] >= 5).astype(int)
df["HEURE_DEPART"] = (df["CRS_DEP_TIME_MIN"] // 60) % 24
df["HEURE_ARRIVEE"] = (df["CRS_ARR_TIME_MIN"] // 60) % 24

df["PERIODE_JOURNEE"] = pd.cut(
    df["HEURE_DEPART"],
    bins=[-1, 5, 11, 17, 23],
    labels=["Nuit", "Matin", "Apres_midi", "Soir"]
)

saisons = {
    12: "Hiver", 1: "Hiver", 2: "Hiver",
    3: "Printemps", 4: "Printemps", 5: "Printemps",
    6: "Ete", 7: "Ete", 8: "Ete",
    9: "Automne", 10: "Automne", 11: "Automne"
}

df["SAISON"] = df["MOIS"].map(saisons)

feries = USFederalHolidayCalendar().holidays(
    start=df["FL_DATE"].min(),
    end=df["FL_DATE"].max()
)

df["FERIE"] = df["FL_DATE"].isin(feries).astype(int)

fenetre = pd.DatetimeIndex([])
for k in range(-2, 3):
    fenetre = fenetre.union(feries + pd.Timedelta(days=k))

df["PERIODE_FERIEE"] = df["FL_DATE"].isin(fenetre).astype(int)
df["HEURE_POINTE"] = df["HEURE_DEPART"].isin(
    [6, 7, 8, 16, 17, 18, 19]
).astype(int)
df["ETAT_ORIGINE"] = df["ORIGIN_CITY"].str.extract(
    r",\s*([A-Z]{2})$"
)[0]

df["ETAT_DEST"] = df["DEST_CITY"].str.extract(
    r",\s*([A-Z]{2})$"
)[0]

df["MEME_ETAT"] = (
    df["ETAT_ORIGINE"] == df["ETAT_DEST"]
).astype(int)

df["ROUTE"] = (
    df["ORIGIN"].astype(str)
    + "_"
    + df["DEST"].astype(str)
)

df["CATEGORIE_DISTANCE"] = pd.cut(
    df["DISTANCE"],
    bins=[0, 500, 1500, 10000],
    labels=["Court", "Moyen", "Long"]
)

df["VITESSE_PREVUE"] = (
    df["DISTANCE"] / df["CRS_ELAPSED_TIME"]
)

df["VITESSE_PREVUE"] = df["VITESSE_PREVUE"].replace(
    [np.inf, -np.inf], np.nan
)
df = df.sort_values("FL_DATE").reset_index(drop=True)

date_coupure = df["FL_DATE"].iloc[int(len(df) * 0.8)]

train = df[df["FL_DATE"] < date_coupure].copy()
test = df[df["FL_DATE"] >= date_coupure].copy()
trafic_origine = train["ORIGIN"].value_counts()
trafic_dest = train["DEST"].value_counts()

hubs_origine = trafic_origine.head(30).index
hubs_dest = trafic_dest.head(30).index

mediane_vitesse = train["VITESSE_PREVUE"].median()

for partie in [train, test]:
    partie["VITESSE_PREVUE"] = partie["VITESSE_PREVUE"].fillna(
        mediane_vitesse
    )

    partie["TRAFIC_ORIGINE"] = (
        partie["ORIGIN"].map(trafic_origine).fillna(0).astype(int)
    )

    partie["TRAFIC_DEST"] = (
        partie["DEST"].map(trafic_dest).fillna(0).astype(int)
    )

    partie["ORIGINE_HUB"] = (
        partie["ORIGIN"].isin(hubs_origine).astype(int)
    )

    partie["DEST_HUB"] = (
        partie["DEST"].isin(hubs_dest).astype(int)
    )
    numeriques = [
    "MOIS", "JOUR_SEMAINE", "WEEKEND",
    "HEURE_DEPART", "HEURE_ARRIVEE",
    "HEURE_POINTE", "FERIE", "PERIODE_FERIEE",
    "CRS_DEP_TIME_MIN", "CRS_ARR_TIME_MIN",
    "DISTANCE", "CRS_ELAPSED_TIME",
    "VITESSE_PREVUE", "MEME_ETAT",
    "ORIGINE_HUB", "DEST_HUB",
    "TRAFIC_ORIGINE", "TRAFIC_DEST"
]

faibles = [
    "AIRLINE_CODE", "SAISON",
    "PERIODE_JOURNEE", "CATEGORIE_DISTANCE"
]

fortes = [
    "ETAT_ORIGINE", "ETAT_DEST",
    "ORIGIN", "DEST", "ROUTE"
]

categorielles = faibles + fortes
colonnes = numeriques + categorielles

train[categorielles] = train[categorielles].astype(str)
test[categorielles] = test[categorielles].astype(str)

X_train = train[colonnes].copy()
X_test = test[colonnes].copy()

y_train = train[CIBLE].copy()
y_test = test[CIBLE].copy()
prepro = ColumnTransformer(
    [
        (
            "faibles",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ),
            faibles
        ),
        (
            "fortes",
            TargetEncoder(
                target_type="binary",
                smooth="auto",
                random_state=42
            ),
            fortes
        )
    ],
    remainder="passthrough"
)

prepro.set_output(transform="pandas")

Xtr = prepro.fit_transform(X_train, y_train)
Xte = prepro.transform(X_test)
assert "ARR_DELAY" not in colonnes
assert Xtr.isna().sum().sum() == 0
assert Xte.isna().sum().sum() == 0
print("Vérifications réussies : pas de fuite, pas de valeurs manquantes")
train_final = train[
    ["FL_DATE"] + colonnes + [CIBLE, "ARR_DELAY"]
].copy()

test_final = test[
    ["FL_DATE"] + colonnes + [CIBLE, "ARR_DELAY"]
].copy()

train_final.to_parquet(
    dossier / "flights_train.parquet",
    index=False
)

test_final.to_parquet(
    dossier / "flights_test.parquet",
    index=False
)

Xtr.to_parquet(dossier / "X_train.parquet", index=False)
Xte.to_parquet(dossier / "X_test.parquet", index=False)

y_train.to_frame().to_parquet(
    dossier / "y_train.parquet",
    index=False
)

y_test.to_frame().to_parquet(
    dossier / "y_test.parquet",
    index=False
)

joblib.dump(prepro, dossier / "preprocesseur.joblib")
print("Date de coupure :", date_coupure)
print("Train :", train_final.shape)
print("Test :", test_final.shape)
print("X_train :", Xtr.shape)
print("X_test :", Xte.shape)
print("Valeurs manquantes :", Xtr.isna().sum().sum() + Xte.isna().sum().sum())
print("Data Leakage : vérification des colonnes effectuée")
print("Fichiers sauvegardés avec succès")

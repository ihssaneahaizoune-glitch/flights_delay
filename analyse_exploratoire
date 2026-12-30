import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")
dossier = Path(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample")
df = pd.read_parquet(dossier / "flights_base.parquet")
print("Dimensions :", df.shape)
print("Doublons :", df.duplicated().sum())
print("Période :", df["FL_DATE"].min(), "→", df["FL_DATE"].max())
print("Compagnies :", df["AIRLINE_CODE"].nunique())
print("Aéroports d'origine :", df["ORIGIN"].nunique())
print("Aéroports de destination :", df["DEST"].nunique())

df.describe().T
manq = (df.isna().mean() * 100).sort_values(ascending=False)
manq = manq[manq > 0]

plt.figure(figsize=(8, 6))
manq.plot(kind="barh", color="steelblue")
plt.xlabel("% de valeurs manquantes")
plt.title("Valeurs manquantes par variable")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
taux = pd.Series({
    "Annulés (%)": df["CANCELLED"].mean() * 100,
    "Déviés (%)": df["DIVERTED"].mean() * 100,
})
print(taux.round(2))

# Vols exploitables pour la modélisation
vols = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].copy()
print("Vols conservés :", len(vols), f"({len(vols)/len(df)*100:.2f} %)")

# Raisons d'annulation
df.loc[df["CANCELLED"] == 1, "CANCELLATION_CODE"].value_counts()
arr = vols["ARR_DELAY"]
print("Moyenne :", round(arr.mean(), 2))
print("Médiane :", arr.median())
print("Écart-type :", round(arr.std(), 2))
print(arr.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
print("Min / Max :", arr.min(), "/", arr.max())

fig, ax = plt.subplots(1, 2, figsize=(13, 4))

ax[0].hist(arr.clip(-60, 180), bins=120, color="steelblue")
ax[0].axvline(15, color="red", linestyle="--", label="Seuil de retard (15 min)")
ax[0].set_xlabel("Retard à l'arrivée (min), tronqué à [-60 ; 180]")
ax[0].set_ylabel("Nombre de vols")
ax[0].legend()

sns.boxplot(x=arr.clip(-60, 180), ax=ax[1], color="lightsteelblue")
ax[1].set_xlabel("Retard à l'arrivée (min)")

plt.tight_layout()
plt.show()
manq.round(2)
vols["RETARD"] = (vols["ARR_DELAY"] > 15).astype(int)

repart = vols["RETARD"].value_counts(normalize=True).sort_index() * 100
print(repart.round(2))
print(vols["RETARD"].value_counts())

plt.figure(figsize=(5, 4))
repart.plot(kind="bar", color=["seagreen", "indianred"])
plt.xticks([0, 1], ["À l'heure (≤ 15 min)", "En retard (> 15 min)"], rotation=0)
plt.ylabel("% des vols")
plt.title("Répartition des classes")
plt.tight_layout()
plt.show()
vols["MOIS"] = vols["FL_DATE"].dt.month
vols["JOUR_SEMAINE"] = vols["FL_DATE"].dt.dayofweek   # 0 = lundi
vols["HEURE_DEP"] = (vols["CRS_DEP_TIME"] // 100).clip(0, 23)

fig, ax = plt.subplots(1, 3, figsize=(16, 4))

vols.groupby("MOIS")["RETARD"].mean().mul(100).plot(kind="bar", ax=ax[0], color="steelblue")
ax[0].set_title("Taux de retard par mois"); ax[0].set_ylabel("% de vols en retard")

jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
vols.groupby("JOUR_SEMAINE")["RETARD"].mean().mul(100).plot(kind="bar", ax=ax[1], color="steelblue")
ax[1].set_xticklabels(jours, rotation=0)
ax[1].set_title("Taux de retard par jour de la semaine")

vols.groupby("HEURE_DEP")["RETARD"].mean().mul(100).plot(kind="line", marker="o", ax=ax[2], color="indianred")
ax[2].set_title("Taux de retard par heure de départ prévue")
ax[2].set_xlabel("Heure")

plt.tight_layout()
plt.show()
# Par compagnie
cie = (vols.groupby("AIRLINE_CODE", observed=True)["RETARD"]
           .agg(taux="mean", nb_vols="size")
           .sort_values("taux", ascending=False))
cie["taux"] *= 100

plt.figure(figsize=(8, 6))
sns.barplot(x=cie["taux"], y=cie.index.astype(str), color="steelblue")
plt.xlabel("% de vols en retard")
plt.title("Taux de retard par compagnie")
plt.tight_layout()
plt.show()

# Par aéroport d'origine (au moins 1 000 vols)
apt = (vols.groupby("ORIGIN", observed=True)["RETARD"]
           .agg(taux="mean", nb_vols="size"))
apt = apt[apt["nb_vols"] >= 1000].copy()
apt["taux"] *= 100
top = apt.sort_values("taux", ascending=False).head(20)

plt.figure(figsize=(8, 7))
sns.barplot(x=top["taux"], y=top.index.astype(str), color="indianred")
plt.xlabel("% de vols en retard")
plt.title("20 aéroports d'origine les plus pénalisés (≥ 1 000 vols)")
plt.tight_layout()
plt.show()
bornes = [0, 250, 500, 1000, 1500, 2000, 3000, 6000]
etiq = ["<250", "250-500", "500-1000", "1000-1500", "1500-2000", "2000-3000", ">3000"]
vols["TRANCHE_DIST"] = pd.cut(vols["DISTANCE"], bins=bornes, labels=etiq)

dist = (vols.groupby("TRANCHE_DIST", observed=True)["RETARD"]
            .agg(taux="mean", nb_vols="size"))
dist["taux"] *= 100
print(dist.round(2))

dist["taux"].plot(kind="bar", color="steelblue", figsize=(8, 4))
plt.ylabel("% de vols en retard")
plt.xlabel("Distance (miles)")
plt.xticks(rotation=0)
plt.title("Taux de retard par tranche de distance")
plt.tight_layout()
plt.show()
echant = vols[["DEP_DELAY", "ARR_DELAY"]].dropna().sample(50_000, random_state=42)

print("Corrélation :", round(echant["DEP_DELAY"].corr(echant["ARR_DELAY"]), 3))

plt.figure(figsize=(6, 6))
plt.scatter(echant["DEP_DELAY"].clip(-30, 300), echant["ARR_DELAY"].clip(-60, 300),
            s=3, alpha=0.2)
plt.xlabel("DEP_DELAY (min)")
plt.ylabel("ARR_DELAY (min)")
plt.title("Retard au départ vs retard à l'arrivée")
plt.tight_layout()
plt.show()
causes = ["DELAY_DUE_CARRIER", "DELAY_DUE_WEATHER", "DELAY_DUE_NAS",
          "DELAY_DUE_SECURITY", "DELAY_DUE_LATE_AIRCRAFT"]
noms = ["Compagnie", "Météo", "Trafic aérien (NAS)", "Sécurité", "Avion en retard"]

retards = vols[vols["RETARD"] == 1]
moyennes = retards[causes].mean()
parts = (retards[causes].sum() / retards[causes].sum().sum() * 100)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].barh(noms, moyennes.values, color="indianred")
ax[0].set_xlabel("Minutes moyennes par vol en retard")
ax[1].barh(noms, parts.values, color="steelblue")
ax[1].set_xlabel("% du total des minutes de retard")
plt.tight_layout()
plt.show()

print(parts.round(1))
num = vols.select_dtypes(include="number")
num = num.drop(columns=["CANCELLED", "DIVERTED"], errors="ignore")

corr = num.sample(500_000, random_state=42).corr()

plt.figure(figsize=(13, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f",
            annot_kws={"size": 7}, linewidths=0.3)
plt.title("Matrice de corrélation des variables numériques")
plt.tight_layout()
plt.show()
synthese = {
    "Nombre de vols": len(df),
    "Vols annulés (%)": round(df["CANCELLED"].mean() * 100, 2),
    "Vols déviés (%)": round(df["DIVERTED"].mean() * 100, 2),
    "Vols exploitables": len(vols),
    "Taux de retard > 15 min (%)": round(vols["RETARD"].mean() * 100, 2),
    "Retard moyen (min)": round(vols["ARR_DELAY"].mean(), 2),
    "Retard médian (min)": vols["ARR_DELAY"].median(),
    "Corrélation DEP/ARR": round(echant["DEP_DELAY"].corr(echant["ARR_DELAY"]), 3),
}
pd.Series(synthese)


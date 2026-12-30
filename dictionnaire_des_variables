%pip install tabulate
import pandas as pd
from pathlib import Path
import tabulate
dossier = Path(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample")
df = pd.read_parquet(dossier / "flights_base.parquet")
print(df.shape)
print(len(df.columns))   
df.dtypes
groupes = {
    "Identifiants": ["AIRLINE", "AIRLINE_DOT", "AIRLINE_CODE", "DOT_CODE", "FL_NUMBER"],
    "Dates et horaires": ["FL_DATE", "CRS_DEP_TIME", "DEP_TIME", "WHEELS_OFF",
                          "WHEELS_ON", "CRS_ARR_TIME", "ARR_TIME"],
    "Géographie et distance": ["ORIGIN", "ORIGIN_CITY", "DEST", "DEST_CITY", "DISTANCE"],
    "Retards et durées": ["DEP_DELAY", "ARR_DELAY", "TAXI_OUT", "TAXI_IN",
                          "CRS_ELAPSED_TIME", "ELAPSED_TIME", "AIR_TIME"],
    "Causes et statuts": ["CANCELLED", "CANCELLATION_CODE", "DIVERTED",
                          "DELAY_DUE_CARRIER", "DELAY_DUE_WEATHER", "DELAY_DUE_NAS",
                          "DELAY_DUE_SECURITY", "DELAY_DUE_LATE_AIRCRAFT"],
}
dispo = {
    "Avant le départ": ["AIRLINE", "AIRLINE_DOT", "AIRLINE_CODE", "DOT_CODE", "FL_NUMBER",
                        "FL_DATE", "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME",
                        "ORIGIN", "ORIGIN_CITY", "DEST", "DEST_CITY", "DISTANCE"],
    "Au moment du départ": ["DEP_TIME", "DEP_DELAY"],
    "Après le vol": ["WHEELS_OFF", "WHEELS_ON", "ARR_TIME", "ARR_DELAY", "TAXI_OUT",
                     "TAXI_IN", "ELAPSED_TIME", "AIR_TIME", "CANCELLED",
                     "CANCELLATION_CODE", "DIVERTED", "DELAY_DUE_CARRIER",
                     "DELAY_DUE_WEATHER", "DELAY_DUE_NAS", "DELAY_DUE_SECURITY",
                     "DELAY_DUE_LATE_AIRCRAFT"],
}
moment = {v: k for k, liste in dispo.items() for v in liste}
def role(v):
    if v == "ARR_DELAY":
        return "Cible"
    if moment[v] == "Avant le départ":
        return "Utilisable"
    return "À exclure (fuite)"

lignes = []
for groupe, cols in groupes.items():
    for c in cols:
        lignes.append({
            "Groupe": groupe,
            "Variable": c,
            "Type": str(df[c].dtype),
            "Disponibilité": moment[c],
            "% manquants": round(df[c].isna().mean() * 100, 2),
            "Rôle": role(c),
        })
tableau = pd.DataFrame(lignes)
tableau
print(set(df.columns) - set(tableau["Variable"]))  
print(tableau["Variable"].duplicated().sum())   
tableau.to_csv(dossier / "dictionnaire_variables.csv", index=False)
print(tableau.to_markdown(index=False))  

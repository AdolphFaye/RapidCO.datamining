import pandas as pd
import numpy as np

DOSSIER = "donnees/"

def charger(afficher=False):

    df = pd.read_csv(DOSSIER + "RapidCo_livraisons.csv")
    if afficher:
        print("Fichier brut :", df.shape)
    if afficher:
        print("Doublons exacts retirés :", df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    if afficher:
        print("Durées à 999 min :", (df["duree_min"] == 999).sum())
    df.loc[df["duree_min"] == 999, "duree_min"] = np.nan
    if afficher:
        print("Distances à 0 km :", (df["distance_km"] == 0).sum())
    df.loc[df["distance_km"] == 0, "distance_km"] = np.nan
    df["retard"] = (df["en_retard"] == "oui").astype(int)
    df["soir"] = (df["creneau"] == "16-20").astype(int)
    df["matin"] = (df["creneau"] == "08-12").astype(int)
    df["entreprise"] = (df["type_client"] == "entreprise").astype(int)
    df["commerce"] = (df["type_client"] == "commerce").astype(int)
    df["ligne_droite_km"] = np.sqrt((df["est_ouest_km"] - 5) ** 2 + (df["nord_sud_km"] - 5) ** 2)
    if afficher:
        print("Fichier nettoyé :", df.shape)
    return df

def charger_chauffeurs():
    return pd.read_csv(DOSSIER + "RapidCo_chauffeurs.csv")

if __name__ == "__main__":

    df = charger(afficher=True)
    print("\nValeurs manquantes après nettoyage :")
    print(df.isna().sum()[df.isna().sum() > 0])
    print("\nPoids par colis (kg) : contrôle d'unité")
    print((df["poids_kg"] / df["nb_colis"]).describe().round(2))
    print("\nVitesse (km/h) : contrôle d'unité de la durée")
    print((df["distance_km"] / (df["duree_min"] / 60)).describe().round(1))
    print("\nRapport distance route / ligne droite depuis le dépôt (5 ; 5)")
    print((df["distance_km"] / df["ligne_droite_km"]).describe().round(2))
    print("Corrélation :", round(df["distance_km"].corr(df["ligne_droite_km"]), 3))

    ch = charger_chauffeurs()
    print("\nChauffeurs :")
    print(ch)
    print("Tous les chauffeurs des livraisons existent :", df["chauffeur"].isin(ch["chauffeur"]).all())
    print("Colis livrés dans le fichier :", df["nb_colis"].sum(), "(le sujet annonce environ 2 400 par jour)")

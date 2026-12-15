# ============================================================
# Questions 7, 8 et 9 — Combien de secteurs, combien de camions, que faire des adresses isolées
# Méthode : DBSCAN (séance 9), comparé à k-means (séance 8)
# ============================================================

# %% Chargement
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from nettoyage import charger, charger_chauffeurs

df = charger()
X = df[["est_ouest_km", "nord_sud_km"]]
# Pas de standardisation : les deux colonnes sont dans la même unité, le kilomètre (séance 9, slide 8).

# %% Regarder avant de calculer
plt.figure(figsize=(6, 5))
plt.scatter(X["est_ouest_km"], X["nord_sud_km"], s=8)
plt.scatter(5, 5, marker="s", color="black", s=60, label="dépôt (5 ; 5)")
plt.xlabel("est-ouest (km)"); plt.ylabel("nord-sud (km)"); plt.legend()
plt.title("Les points de livraison")
plt.savefig("figures/q7_nuage.png", dpi=150)
plt.show()

# %% Choisir minPts puis ε (séance 9, slides 16 à 18)
# minPts = 2 x nombre de colonnes = 4. ε se lit au décollage de la courbe des distances au 4e voisin.
MIN_PTS = 4
d = NearestNeighbors(n_neighbors=MIN_PTS).fit(X).kneighbors(X)[0][:, -1]
plt.plot(np.sort(d))
plt.ylabel(f"distance au {MIN_PTS}e voisin (km)"); plt.xlabel("points, triés")
plt.title("Courbe pour choisir ε")
plt.savefig("figures/q7_courbe_epsilon.png", dpi=150)
plt.show()
print("Centiles 90, 95, 98 % :", np.quantile(d, [0.90, 0.95, 0.98]).round(2))

# %% Balayage de ε : on cherche la plage où le résultat ne bouge plus
for eps in np.arange(0.15, 0.85, 0.05):
    lab = DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(X)
    print(f"ε = {eps:.2f} km : {len(set(lab) - {-1})} secteurs, {(lab == -1).sum()} adresses isolées")
# De 0,30 à 0,80 km, il y a toujours 4 secteurs : le nombre de secteurs est un résultat, pas un réglage.

# Même vérification avec d'autres minPts
for mp in [3, 5, 6, 8]:
    lab = DBSCAN(eps=0.5, min_samples=mp).fit_predict(X)
    print(f"minPts = {mp} : {len(set(lab) - {-1})} secteurs, {(lab == -1).sum()} isolées")

# %% Le découpage retenu : ε = 0,5 km, au milieu de la plage stable 0,40 – 0,60
EPS = 0.5
db = DBSCAN(eps=EPS, min_samples=MIN_PTS).fit(X)
df["secteur"] = db.labels_            # −1 = adresse isolée (bruit)
print(df["secteur"].value_counts().sort_index())

# DBSCAN n'a pas de centroïde : on calcule nous-mêmes le centre de chaque secteur
centres = df[df["secteur"] >= 0].groupby("secteur")[["est_ouest_km", "nord_sud_km"]].mean().round(2)
print(centres)

# %% Comparaison avec k-means, k = 4 (séance 8) : les parts rondes suivent-elles les mêmes zones ?
df["kmeans"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(X)
print(pd.crosstab(df["secteur"], df["kmeans"]))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for s in sorted(df["secteur"].unique()):
    p = df[df["secteur"] == s]
    if s == -1:
        ax[0].scatter(p["est_ouest_km"], p["nord_sud_km"], s=25, color="grey", marker="x", label="isolées")
    else:
        ax[0].scatter(p["est_ouest_km"], p["nord_sud_km"], s=8, label=f"secteur {s}")
ax[0].scatter(5, 5, marker="s", color="black", s=60)
ax[0].set_title(f"DBSCAN (ε = {EPS} km, minPts = {MIN_PTS})"); ax[0].legend()
ax[1].scatter(df["est_ouest_km"], df["nord_sud_km"], c=df["kmeans"], s=8, cmap="tab10")
ax[1].set_title("k-means, k = 4")
plt.savefig("figures/q7_secteurs.png", dpi=150)
plt.show()

# %% Nommer les secteurs, et refaire la question 1 avec le vrai découpage
profil = df.groupby("secteur").agg(
    livraisons=("livraison_id", "count"),
    colis=("nb_colis", "sum"),
    poids_kg=("poids_kg", "sum"),
    distance_depot_km=("distance_km", "mean"),
    taux_retard=("retard", "mean"),
).round(2)
profil = profil.join(centres)
print(profil)
print((df.groupby(["secteur", "creneau"])["retard"].mean().unstack() * 100).round(0))

# ============================================================
# Question 8 — Les camions sont-ils équilibrés, et combien en faut-il ?
# ============================================================

# %% Charge de chaque secteur, par créneau
charge = df[df["secteur"] >= 0].groupby(["secteur", "creneau"]).agg(
    arrets=("livraison_id", "count"),
    poids_kg=("poids_kg", "sum"),
    minutes=("duree_min", "sum"),
).round(0)
print(charge)

# Équilibre : écart entre le secteur le plus chargé et le moins chargé
total = df[df["secteur"] >= 0].groupby("secteur").agg(arrets=("livraison_id", "count"), poids_kg=("poids_kg", "sum"))
print(total)
print("Rapport plus chargé / moins chargé — arrêts :", round(total["arrets"].max() / total["arrets"].min(), 2),
      "; poids :", round(total["poids_kg"].max() / total["poids_kg"].min(), 2))

# %% Combien d'arrêts un camion peut-il faire sur un créneau sans prendre de retard ?
# On mesure sur les tournées actuelles (un chauffeur sur un créneau).
actuelles = df.groupby(["chauffeur", "creneau"]).agg(arrets=("retard", "size"), retard=("retard", "mean"))
actuelles["tranche"] = pd.cut(actuelles["arrets"], [0, 9, 12, 15, 30])
print(actuelles.groupby("tranche", observed=True)["retard"].agg(["count", "mean"]).round(2))
ARRETS_MAX = 15      # jusqu'à 15 arrêts le taux de retard reste vers 30 % ; au-delà, il bondit à 54 %

# Capacité : les camions sont loin d'être pleins, le poids ne limite pas
ch = charger_chauffeurs()
print("Capacités disponibles (kg) :", ch["capacite_kg"].value_counts().to_dict())
CAPACITE = 800       # capacité médiane de la flotte

# %% Camions par tournée = le plus grand des deux besoins (arrêts, poids)
charge["camions_arrets"] = np.ceil(charge["arrets"] / ARRETS_MAX)
charge["camions_poids"] = np.ceil(charge["poids_kg"] / CAPACITE)
charge["camions"] = charge[["camions_arrets", "camions_poids"]].max(axis=1)
charge["arrets_par_camion"] = (charge["arrets"] / charge["camions"]).round(1)
charge["poids_par_camion"] = (charge["poids_kg"] / charge["camions"]).round(0)
print(charge)

par_creneau = charge.groupby("creneau")["camions"].sum()
print("Camions nécessaires par créneau :", par_creneau.to_dict())

# Les adresses isolées : une tournée dédiée par créneau si elles existent
isolees_par_creneau = df[df["secteur"] == -1].groupby("creneau").size()
camions_isolees = np.ceil(isolees_par_creneau / ARRETS_MAX)
besoin = par_creneau.add(camions_isolees, fill_value=0)
print("Avec les adresses isolées :", besoin.to_dict())
print(f"Camions nécessaires : {int(besoin.max())} (un camion fait les trois créneaux), contre {len(ch)} aujourd'hui")
print("Tournées : ", int(charge["camions"].sum() + camions_isolees.sum()), "par jour")

# ============================================================
# Question 9 — Les adresses isolées : combien de kilomètres coûtent-elles, et qu'en faire ?
# ============================================================

# %% Qui sont-elles ?
isolees = df[df["secteur"] == -1].copy()
membres = df[df["secteur"] >= 0]
print(isolees[["livraison_id", "est_ouest_km", "nord_sud_km", "nb_colis", "creneau", "distance_km", "retard"]])

# %% Le détour : distance de chaque adresse isolée au point de secteur le plus proche
# Un camion de secteur qui va la livrer fait l'aller et le retour depuis sa zone.
# distance_km est une distance routière, environ 1,5 fois la ligne droite (voir nettoyage.py).
voisin = NearestNeighbors(n_neighbors=1).fit(membres[["est_ouest_km", "nord_sud_km"]])
isolees["detour_ligne_droite_km"] = voisin.kneighbors(isolees[["est_ouest_km", "nord_sud_km"]])[0][:, 0]
isolees["detour_route_km"] = (isolees["detour_ligne_droite_km"] * 1.5 * 2).round(2)   # aller-retour, par la route
print(isolees[["livraison_id", "nb_colis", "detour_route_km"]])

print(f"Adresses isolées : {len(isolees)} ({len(isolees) / len(df):.1%} des livraisons), "
      f"{isolees['nb_colis'].sum()} colis")
print(f"Kilomètres de détour par jour : {isolees['detour_route_km'].sum():.1f} km")
print(f"Kilomètres par colis — isolées : {isolees['distance_km'].sum() / isolees['nb_colis'].sum():.2f} ; "
      f"secteurs : {membres['distance_km'].sum() / membres['nb_colis'].sum():.2f}")
print(f"Taux de retard — isolées : {isolees['retard'].mean():.0%} ; secteurs : {membres['retard'].mean():.0%}")
print(f"Pénalités sur les isolées : {(isolees['nb_colis'] * isolees['retard']).sum() * 18} €")

df.to_csv("data/livraisons_avec_secteurs.csv", index=False)

# ============================================================
# Questions 5 et 6 — Prévoir le retard dès la commande, puis garder les 50 meilleures alertes
# Méthode : k plus proches voisins (séance 4), standardisation dans un pipeline,
# choix de k par validation croisée stratifiée
# ============================================================

# %% Chargement
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from nettoyage import charger

df = charger().dropna(subset=["distance_km"])   # 3 distances impossibles écartées
y = df["retard"]
print("Livraisons :", len(df), "— taux de retard :", round(y.mean(), 3))

# %% Ce qui est connu au moment où la commande entre
# Oui : l'adresse (donc la distance au dépôt), le nombre de colis, le créneau, le type de client.
# Non : la durée réelle et le chauffeur (connus après coup). Les utiliser serait une fuite de données.
# Le score à battre : répondre « pas de retard » à tout le monde (séance 1, le score qui ment).
print(f"Exactitude si on répond toujours « à l'heure » : {1 - y.mean():.1%}")

# %% Quelles colonnes ? On compare plusieurs jeux en validation croisée (séance 4, slide 18)
cv = StratifiedKFold(5, shuffle=True, random_state=42)   # même proportion de retards dans chaque paquet

jeux = {
    "créneau seul": ["soir", "matin"],
    "position seule": ["est_ouest_km", "nord_sud_km"],
    "distance + créneau": ["distance_km", "soir", "matin"],
    "distance + créneau + colis": ["distance_km", "soir", "matin", "nb_colis"],
    "position + distance + créneau + colis": ["est_ouest_km", "nord_sud_km", "distance_km", "soir", "matin", "nb_colis"],
}
for nom, colonnes in jeux.items():
    scores = []
    for k in [5, 11, 21, 31, 51]:
        modele = make_pipeline(StandardScaler(), KNeighborsClassifier(k))   # standardisé dans chaque tour
        scores.append(float(round(cross_val_score(modele, df[colonnes], y, cv=cv).mean(), 3)))
    print(f"{nom:40s}", scores)

# %% Le jeu retenu, et le choix de k
colonnes = ["distance_km", "soir", "matin", "nb_colis"]
X = df[colonnes]
for k in [5, 11, 21, 31, 41, 51, 71]:
    s = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=cv)
    print(f"k = {k:2d} : justesse {s.mean():.3f}  (écart-type entre paquets {s.std():.3f})")
K = 31

# %% Ce que le modèle détecte vraiment (l'exactitude ne suffit pas)
# cross_val_predict : chaque livraison reçoit la probabilité calculée par le modèle
# entraîné sur les quatre autres paquets, donc sur des données qu'il n'a jamais vues.
modele = make_pipeline(StandardScaler(), KNeighborsClassifier(K))
df["proba_retard"] = cross_val_predict(modele, X, y, cv=cv, method="predict_proba")[:, 1]
df["alerte"] = (df["proba_retard"] >= 0.5).astype(int)

vrais = ((df["alerte"] == 1) & (y == 1)).sum()
print(f"Exactitude : {(df['alerte'] == y).mean():.1%}")
print(f"Retards détectés : {vrais} sur {y.sum()} ({vrais / y.sum():.0%})")
print(f"Alertes justes : {vrais} sur {df['alerte'].sum()} ({vrais / df['alerte'].sum():.0%})")

# %% Exemple pour le planificateur (predict_proba montre l'hésitation, séance 4 slide 21)
modele.fit(X, y)
exemples = pd.DataFrame(
    [[3, 0, 1, 4], [6, 0, 1, 4], [3, 1, 0, 4], [6, 1, 0, 4], [8, 1, 0, 6]], columns=colonnes)
exemples["proba_retard"] = modele.predict_proba(exemples)[:, 1].round(2)
print(exemples)

# ============================================================
# Question 6 — 50 alertes par jour seulement : lesquelles garder ?
# Le fichier contient 2 821 colis, proche des 2 400 colis par jour annoncés : on le traite comme
# une journée. 50 alertes = les 50 livraisons dont la probabilité de retard est la plus haute.
# ============================================================

# %% Classer les livraisons par probabilité, garder les 50 premières
classement = df.sort_values("proba_retard", ascending=False)
top50 = classement.head(50)
print(f"Seuil de probabilité atteint par la 50e alerte : {top50['proba_retard'].min():.2f}")
print(f"Vrais retards parmi les 50 alertes : {top50['retard'].sum()} ({top50['retard'].mean():.0%})")
print(f"Colis en retard évités si on agit sur ces 50 : {(top50['nb_colis'] * top50['retard']).sum()}")

# Comparaison : 50 livraisons tirées au hasard, ou 50 livraisons du soir tirées au hasard
print(f"Au hasard : {y.mean():.0%} de vrais retards, soit {50 * y.mean():.0f} sur 50")
print(f"Au hasard parmi le soir : {y[df['soir'] == 1].mean():.0%}, soit {50 * y[df['soir'] == 1].mean():.0f} sur 50")

# Qui sont ces 50 livraisons ?
print(top50[["distance_km", "nb_colis", "creneau"]].describe().round(1))
print(top50["creneau"].value_counts())

# %% Précision selon le nombre d'alertes gardées : plus on en garde, plus il y a de fausses alertes
nombres = [10, 25, 50, 75, 100, 150, 200]
precision = [classement.head(n)["retard"].mean() for n in nombres]
for n, p in zip(nombres, precision):
    print(f"{n:3d} alertes : {p:.0%} de vrais retards")

plt.plot(nombres, [p * 100 for p in precision], marker="o")
plt.axhline(y.mean() * 100, color="grey", linestyle="--", label="au hasard")
plt.axvline(50, color="#C44E52", linestyle=":", label="50 alertes")
plt.xlabel("nombre d'alertes traitées par jour")
plt.ylabel("part de vrais retards (%)")
plt.title("Plus on traite d'alertes, plus il y a de fausses alertes")
plt.legend()
plt.savefig("figures/q6_alertes.png", dpi=150)
plt.show()

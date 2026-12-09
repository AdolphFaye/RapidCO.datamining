import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from nettoyage import charger

df = charger()
d = df.dropna(subset=["duree_min", "distance_km"]).copy()
print("Lignes utilisables :", len(d))
print(d[["duree_min", "distance_km", "nb_colis", "poids_kg", "soir", "matin", "entreprise", "commerce"]].corr().round(2))

colonnes = ["distance_km", "nb_colis", "soir", "matin", "entreprise", "commerce"]
X = d[colonnes]
y = d["duree_min"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
rmse_moyenne = mean_squared_error(y_te, [y_tr.mean()] * len(y_te)) ** 0.5
seule = LinearRegression().fit(X_tr[["distance_km"]], y_tr)
modele = LinearRegression().fit(X_tr, y_tr)

def juger(nom, m, Xa, Xt):
    for lot, Xl, yl in [("apprentissage", Xa, y_tr), ("test", Xt, y_te)]:
        p = m.predict(Xl)
        print(f"{nom:28s} {lot:13s} RMSE = {mean_squared_error(yl, p) ** 0.5:5.2f} min   R² = {r2_score(yl, p):.3f}")

print(f"Modèle « moyenne »            test          RMSE = {rmse_moyenne:5.2f} min")
juger("Distance seule", seule, X_tr[["distance_km"]], X_te[["distance_km"]])
juger("Distance + colis + créneau", modele, X_tr, X_te)

print(f"Durée de base : {modele.intercept_:.1f} min")
for c, coef in zip(colonnes, modele.coef_):
    print(f"  {c:12s} : {coef:+.2f} min")

for k in [5, 10, 20, 50]:
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(k)).fit(X_tr, y_tr)
    p = knn.predict(X_te)
    print(f"kNN k = {k:2d} : RMSE test = {mean_squared_error(y_te, p) ** 0.5:.2f} min")

final = LinearRegression().fit(X, y)
print("Formule finale :")
print(f"durée = {final.intercept_:.1f} " + " ".join(
    f"{coef:+.2f} × {c}" for c, coef in zip(colonnes, final.coef_)))

d["predit"] = final.predict(X)
d["residu"] = d["duree_min"] - d["predit"]
print("Résidus, 10e et 90e centiles :", d["residu"].quantile([0.1, 0.9]).round(1).tolist())

exemple = pd.DataFrame([[5, 4, 1, 0, 0, 0]], columns=colonnes)
print(f"Exemple 5 km, 4 colis, soir, particulier : {final.predict(exemple)[0]:.0f} min")


# Question 4

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(d["predit"], d["residu"], s=8, alpha=0.5)
ax[0].axhline(0, color="black")
ax[0].set_xlabel("durée prédite (min)")
ax[0].set_ylabel("résidu (min)")
ax[0].set_title("Résidus selon la prédiction")
ax[1].scatter(d["distance_km"], d["residu"], s=8, alpha=0.5)
ax[1].axhline(0, color="black")
ax[1].set_xlabel("distance (km)")
ax[1].set_title("Résidus selon la distance")
plt.tight_layout()
plt.savefig("figures/q4_residus.png", dpi=150)
plt.show()

def erreur_par(groupe):
    t = d.groupby(groupe, observed=True)["residu"].agg(
        effectif="count",
        biais="mean",
        rmse=lambda r: (r ** 2).mean() ** 0.5,
    ).round(2)
    print(t, "\n")


d["tranche_distance"] = pd.cut(d["distance_km"], [0, 2, 4, 6, 8, 10])
d["tranche_colis"] = pd.cut(d["nb_colis"], [0, 2, 4, 6, 10])
erreur_par("tranche_distance")
erreur_par("tranche_colis")
erreur_par("creneau")
erreur_par("type_client")
d["vitesse_kmh"] = d["distance_km"] / (d["duree_min"] / 60)

print(d["vitesse_kmh"].describe().round(1))
lentes = d[d["vitesse_kmh"] < 5]
print(f"{len(lentes)} courses à moins de 5 km/h :")
print(lentes[["distance_km", "duree_min", "predit", "residu", "nb_colis", "creneau"]].round(1))
print("Distances apprises : de", d["distance_km"].min(), "à", d["distance_km"].max(), "km")
print("Colis par livraison appris : de", d["nb_colis"].min(), "à", d["nb_colis"].max())
print("Livraisons à plus de 8 km :", (d["distance_km"] > 8).sum(), "; à plus de 7 colis :", (d["nb_colis"] > 7).sum())

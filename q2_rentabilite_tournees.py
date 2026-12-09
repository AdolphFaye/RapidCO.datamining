import pandas as pd
import matplotlib.pyplot as plt
from nettoyage import charger

df = charger()
df["colis_en_retard"] = df["nb_colis"] * df["retard"]

tournees = df.groupby(["chauffeur", "creneau"]).agg(
    arrets=("livraison_id", "count"),
    colis=("nb_colis", "sum"),
    minutes=("duree_min", "sum"),
    km=("distance_km", "sum"),
    colis_en_retard=("colis_en_retard", "sum"),
).reset_index()

tournees["minutes_par_colis"] = tournees["minutes"] / tournees["colis"]
tournees["km_par_colis"] = tournees["km"] / tournees["colis"]
tournees["penalite_par_colis"] = tournees["colis_en_retard"] * 18 / tournees["colis"]
print(tournees.describe().round(2))

tournees["taille"] = pd.qcut(tournees["colis"], 3, labels=["petites", "moyennes", "grosses"])
par_taille = tournees.groupby("taille", observed=True)[
    ["colis", "minutes_par_colis", "km_par_colis", "penalite_par_colis"]
].mean().round(2)
print(par_taille)
print(tournees[["colis", "minutes_par_colis", "km_par_colis", "penalite_par_colis"]].corr().round(2))
print(tournees.groupby(["creneau", "taille"], observed=True)[
    ["colis", "minutes_par_colis", "penalite_par_colis"]].mean().round(2))

gain_minutes = par_taille.loc["petites", "minutes_par_colis"] - par_taille.loc["grosses", "minutes_par_colis"]
surcout_penalite = par_taille.loc["grosses", "penalite_par_colis"] - par_taille.loc["petites", "penalite_par_colis"]
print(f"Gain de temps par colis : {gain_minutes:.2f} min")
print(f"Surcoût de pénalité par colis : {surcout_penalite:.2f} €")
print(f"Pour que les grosses tournées soient plus rentables, une minute de chauffeur devrait coûter "
      f"plus de {surcout_penalite / gain_minutes:.1f} €")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(par_taille.index.astype(str), par_taille["minutes_par_colis"], color="#4C72B0")
ax[0].set_title("Minutes de trajet par colis")
ax[1].bar(par_taille.index.astype(str), par_taille["penalite_par_colis"], color="#C44E52")
ax[1].set_title("Pénalité par colis (€)")
fig.suptitle("Taille de tournée : un gain de temps minime, des pénalités en hausse")
plt.tight_layout()
plt.savefig("figures/q2_taille_tournees.png", dpi=150)
plt.show()

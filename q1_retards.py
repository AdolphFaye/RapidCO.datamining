import pandas as pd
import matplotlib.pyplot as plt
from nettoyage import charger, charger_chauffeurs

df = charger()
df["zone_eo"] = pd.cut(df["est_ouest_km"], [0, 3, 6, 10], labels=["Ouest", "Centre", "Est"])
df["zone_ns"] = pd.cut(df["nord_sud_km"], [0, 3, 6, 10], labels=["Sud", "Centre", "Nord"])
df["secteur"] = df["zone_eo"].astype(str) + "-" + df["zone_ns"].astype(str)

taux_global = df["retard"].mean()
print(f"Taux de retard global : {taux_global:.1%} sur {len(df)} livraisons")

def taux_par(colonne):
    t = df.groupby(colonne, observed=True)["retard"].agg(effectif="count", taux_retard="mean")
    t["taux_retard"] = (t["taux_retard"] * 100).round(1)
    return t.sort_values("taux_retard", ascending=False)

for colonne in ["creneau", "secteur", "chauffeur"]:
    t = taux_par(colonne)
    print(f"\n--- Taux de retard par {colonne} ---")
    print(t)
    print("Écart entre le plus haut et le plus bas :",
          round(t["taux_retard"].max() - t["taux_retard"].min(), 1), "points")

print("\n--- Taux de retard (%) par secteur, dans chaque créneau ---")
print((df.groupby(["secteur", "creneau"])["retard"].mean().unstack() * 100).round(0))

df["tranche_distance"] = pd.cut(df["ligne_droite_km"], [0, 2, 3, 4, 5, 7])
print("\n--- Taux de retard (%) selon la distance au dépôt, dans chaque créneau ---")
print((df.groupby(["tranche_distance", "creneau"], observed=True)["retard"].mean().unstack() * 100).round(0))

taux_creneau = df.groupby("creneau")["retard"].mean()
part = df.groupby("chauffeur")["creneau"].value_counts(normalize=True).unstack()
chauffeurs = pd.DataFrame({
    "effectif": df.groupby("chauffeur").size(),
    "part_16_20": (part["16-20"] * 100).round(0),
    "taux_reel": (df.groupby("chauffeur")["retard"].mean() * 100).round(1),
    "taux_attendu": ((part * taux_creneau).sum(axis=1) * 100).round(1),
})
chauffeurs["ecart"] = chauffeurs["taux_reel"] - chauffeurs["taux_attendu"]
print("\n--- Chauffeurs : taux réel et taux attendu ---")
print(chauffeurs.sort_values("taux_reel", ascending=False))
print("\n--- Taux de retard (%) par chauffeur, dans chaque créneau ---")
print((df.groupby(["chauffeur", "creneau"])["retard"].mean().unstack() * 100).round(0))
print("Effectif moyen d'un chauffeur sur un créneau :",
      round(df.groupby(["chauffeur", "creneau"]).size().mean(), 1), "livraisons")

ch = charger_chauffeurs().set_index("chauffeur")
chauffeurs = chauffeurs.join(ch)
print("Corrélation ancienneté / écart au taux attendu :",
      round(chauffeurs["anciennete_mois"].corr(chauffeurs["ecart"]), 2))
print(chauffeurs.groupby("type_vehicule")[["taux_reel", "ecart"]].mean().round(1))

penalites = (df["nb_colis"] * df["retard"]).groupby(df["creneau"]).sum() * 18
print("\n--- Pénalités par créneau (€) ---")
print(penalites)
print(f"Part du créneau 16-20 : {penalites['16-20'] / penalites.sum():.0%}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
taux_par("creneau")["taux_retard"].sort_index().plot.bar(ax=ax[0], color="#C44E52")
ax[0].set_title("Taux de retard par créneau (%)")
(df.groupby(["tranche_distance", "creneau"], observed=True)["retard"].mean().unstack() * 100).plot(
    ax=ax[1], marker="o")
ax[1].set_title("Taux de retard (%) selon la distance au dépôt")
ax[1].set_xlabel("distance au dépôt à vol d'oiseau (km)")
plt.tight_layout()
plt.savefig("figures/q1_retards.png", dpi=150)
plt.show()

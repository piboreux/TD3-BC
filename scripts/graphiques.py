# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Configuration
graines = [0, 1, 2]
dossier_resultats = Path("results")
dossier_graphiques = dossier_resultats / "graphiques"
dossier_graphiques.mkdir(parents=True, exist_ok=True)

# Chargement des évaluations
donnees = {}

for graine in graines:
    fichier = dossier_resultats / f"seed_{graine}" / "evaluations.csv"

    if not fichier.exists():
        raise FileNotFoundError(f"Fichier introuvable : {fichier}")

    with open(fichier, newline="") as f:
        lecteur = csv.DictReader(f)
        lignes = list(lecteur)

    steps = [int(ligne["step"]) for ligne in lignes]
    retours = [float(ligne["retour_moyen"]) for ligne in lignes]

    donnees[graine] = {
        "steps": np.array(steps),
        "retours": np.array(retours)
    }


# Vérification : mêmes étapes pour toutes les graines
steps = donnees[graines[0]]["steps"]

for graine in graines[1:]:
    if not np.array_equal(steps, donnees[graine]["steps"]):
        raise ValueError("Les étapes d'évaluation ne correspondent pas.")


# Construction de la matrice des retours
matrice = np.array([
    donnees[graine]["retours"] for graine in graines
])

moyennes = np.mean(matrice, axis=0)
ecarts_types = np.std(matrice, axis=0, ddof=1)


# GRAPHIQUE 1 : courbes individuelles
plt.figure(figsize=(10, 6))

for graine in graines:
    plt.plot(
        donnees[graine]["steps"],
        donnees[graine]["retours"],
        marker="o",
        label=f"Seed {graine}"
    )

plt.xlabel("Nombre de pas d'entraînement")
plt.ylabel("Retour moyen sur 10 épisodes")
plt.title("TD3 - Évolution des performances pour trois graines")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(dossier_graphiques / "courbes_individuelles.png", dpi=300)
plt.close()


# GRAPHIQUE 2 : moyenne et écart-type
plt.figure(figsize=(10, 6))

plt.plot(
    steps,
    moyennes,
    marker="o",
    label="Retour moyen"
)

plt.fill_between(
    steps,
    moyennes - ecarts_types,
    moyennes + ecarts_types,
    alpha=0.2,
    label="± 1 écart-type"
)

plt.xlabel("Nombre de pas d'entraînement")
plt.ylabel("Retour moyen sur 10 épisodes")
plt.title("TD3 - Moyenne et variabilité sur trois graines")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(dossier_graphiques / "moyenne_ecart_type.png", dpi=300)
plt.close()


# CSV 1 : statistiques à chaque étape
with open(dossier_graphiques / "statistiques_par_pas.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "retour_moyen", "ecart_type"])

    for i, step in enumerate(steps):
        writer.writerow([
            step,
            moyennes[i],
            ecarts_types[i]
        ])


# CSV 2 : meilleures et dernières performances par graine
with open(dossier_graphiques / "resume_performances.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "seed",
        "meilleure_evaluation",
        "step_meilleure_evaluation",
        "evaluation_finale"
    ])

    for graine in graines:
        retours = donnees[graine]["retours"]
        meilleur_indice = np.argmax(retours)

        writer.writerow([
            graine,
            retours[meilleur_indice],
            steps[meilleur_indice],
            retours[-1]
        ])


# Résumé dans le terminal
print("\n===== RÉSUMÉ DES PERFORMANCES =====")

for graine in graines:
    retours = donnees[graine]["retours"]
    meilleur_indice = np.argmax(retours)

    print(f"\nSeed {graine}")
    print(f"  Meilleure évaluation : {retours[meilleur_indice]:.2f}")
    print(f"  Étape correspondante : {steps[meilleur_indice]}")
    print(f"  Évaluation finale    : {retours[-1]:.2f}")

print("\n===== MOYENNE DES TROIS GRAINES =====")
print(f"Meilleure moyenne : {np.max(moyennes):.2f}")
print(f"Étape             : {steps[np.argmax(moyennes)]}")
print(f"Moyenne finale    : {moyennes[-1]:.2f}")
print(f"Écart-type final  : {ecarts_types[-1]:.2f}")

print("\nFichiers générés dans :", dossier_graphiques)

# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

import csv
import statistics
import matplotlib.pyplot as plt
from pathlib import Path

dossier = Path("results")

algorithmes = {
    "TD3 personnel": dossier / "seed_{}" / "evaluations.csv",
    "Spinning Up": dossier / "spinningup_reference" / "seed_{}" / "evaluations.csv"
}

resultats = {}

for nom, chemin in algorithmes.items():
    donnees = {}

    for seed in range(3):
        fichier = Path(str(chemin).format(seed))

        with open(fichier, newline="") as f:
            lecteur = csv.DictReader(f)

            for ligne in lecteur:
                step = int(ligne["step"])
                retour = float(ligne["retour_moyen"])
                donnees.setdefault(step, []).append(retour)

    resultats[nom] = {
        "moyenne": {
            step: statistics.mean(valeurs)
            for step, valeurs in donnees.items()
        },
        "ecart_type": {
            step: statistics.stdev(valeurs)
            for step, valeurs in donnees.items()
        }
    }

plt.figure(figsize=(10, 6))

for nom, donnees in resultats.items():
    steps = sorted(donnees["moyenne"])
    moyennes = [donnees["moyenne"][s] for s in steps]
    ecarts = [donnees["ecart_type"][s] for s in steps]

    plt.plot(steps, moyennes, marker="o", label=nom)
    plt.fill_between(
        steps,
        [m - e for m, e in zip(moyennes, ecarts)],
        [m + e for m, e in zip(moyennes, ecarts)],
        alpha=0.15
    )

plt.xlabel("Nombre d'étapes d'entraînement")
plt.ylabel("Retour moyen sur 10 épisodes")
plt.title("Comparaison TD3 personnel et Spinning Up")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

fichier_sortie = dossier / "comparaison_td3_spinningup.png"
plt.savefig(fichier_sortie, dpi=300)
plt.close()

print("\n===== RETOURS MOYENS FINAUX =====")

for nom, donnees in resultats.items():
    derniere_etape = max(donnees["moyenne"])
    moyenne = donnees["moyenne"][derniere_etape]
    ecart = donnees["ecart_type"][derniere_etape]
    print(f"{nom}: {moyenne:.2f} ± {ecart:.2f}")

print(f"\nGraphique sauvegardé : {fichier_sortie}")

# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

import gymnasium as gym
import numpy as np
import csv
import os

# Évaluation d'une politique entièrement aléatoire
env = gym.make("Pendulum-v1")

retours = []

for eval_seed in range(100, 110):

    # Initialisation reproductible de l'environnement
    s, info = env.reset(seed=eval_seed)

    # Générateur aléatoire propre à cet épisode
    rng = np.random.default_rng(eval_seed)

    retour = 0

    while True:
        # Action normalisée aléatoire dans [-1, 1]
        u = rng.uniform(-1, 1)

        # Conversion vers l'action physique dans [-2, 2]
        a = np.array([2 * u], dtype=np.float32)

        # Interaction avec l'environnement
        s_next, reward, terminated, truncated, info = env.step(a)

        retour += reward
        s = s_next

        if terminated or truncated:
            break

    retours.append(retour)
    print(f"Épisode {eval_seed} : {retour:.2f}")

env.close()

# Statistiques globales
retour_moyen = np.mean(retours)
ecart_type = np.std(retours, ddof=1)

print("\n===== POLITIQUE ALÉATOIRE =====")
print(f"Nombre d'épisodes : {len(retours)}")
print(f"Retour moyen      : {retour_moyen:.2f}")
print(f"Écart-type        : {ecart_type:.2f}")

# Sauvegarde des résultats
os.makedirs("results", exist_ok=True)

with open("results/evaluation_aleatoire.csv", "w", newline="") as fichier:
    writer = csv.writer(fichier)
    writer.writerow(["episode", "retour"])
    for i, retour in enumerate(retours, start=100):
        writer.writerow([i, retour])

print("\nRésultats sauvegardés dans resultats/evaluation_aleatoire.csv")

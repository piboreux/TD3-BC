# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)


import gymnasium as gym
import numpy as np

from src.replay_buffer import ReplayBuffer
from src.td3 import TD3

import torch
import os

import random
import argparse

import time
debut = time.time()

# Gestion de la graine aléatoire
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

seed = args.seed

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

print(f"Graine utilisée : {seed}")

def evaluer(agent):
    env_eval = gym.make("Pendulum-v1")
    retours = []

    # Évaluer sur 10 épisodes avec les graines 100 à 109
    for eval_seed in range(100, 110):
        s, info = env_eval.reset(seed=eval_seed)
        retour = 0

        while True:
            # Action de l'acteur sans bruit d'exploration
            u = agent.select_action(s, noise_std=0.0)

            # Conversion vers l'action physique
            a = np.array([2 * u], dtype=np.float32)

            # Interaction avec l'environnement
            s_next, reward, terminated, truncated, info = env_eval.step(a)

            retour += reward
            s = s_next

            if terminated or truncated:
                break

        retours.append(retour)

    env_eval.close()

    retour_moyen = np.mean(retours)

    print("===== ÉVALUATION =====")
    print("Retours par épisode :", retours)
    print(f"Retour moyen : {retour_moyen:.2f}")

    return retour_moyen

def sauvegarder_checkpoint(agent, chemin):
    checkpoint = {
        "acteur": agent.acteur.state_dict(),
        "critique1": agent.critique1.state_dict(),
        "critique2": agent.critique2.state_dict(),

        "acteur_cible": agent.acteur_cible.state_dict(),
        "critique1_cible": agent.critique1_cible.state_dict(),
        "critique2_cible": agent.critique2_cible.state_dict(),

        "optimizer_actor": agent.optimizer_actor.state_dict(),
        "optimizer_critic": agent.optimizer_critic.state_dict(),

        "nb_pas": agent.nb_pas
    }

    torch.save(checkpoint, chemin)
    print(f"Checkpoint sauvegardé : {chemin}")


# Initialisation
env = gym.make("Pendulum-v1")
replay_buffer = ReplayBuffer(capacity=50000)
agent = TD3()

total_steps = 50000
batch_size = 128
episode_id = 0
episodes_finished = 0


s, info = env.reset(seed=seed) #initialiser le premier état

# Dossier propre à chaque entraînement
run_dir = f"results/seed_{seed}"
os.makedirs(run_dir, exist_ok=True)

historique_evaluations = []


################"# Collecte et apprentissage ################"#
for step in range(total_steps):

    # Phase 1 : actions aléatoires pendant les 5000 premiers pas
    if step < 5000:
        u = np.random.uniform(-1, 1)

    # Phase 2 : actions choisies par l'acteur avec bruit d'exploration
    else:
        u = agent.select_action(s, noise_std=0.1)

    # Conversion vers l'action physique attendue par Pendulum
    a = np.array([2 * u], dtype=np.float32)

    # Interaction avec l'environnement
    s_next, reward, terminated, truncated, info = env.step(a)

    # Stockage de la transition
    replay_buffer.add(
        s, u, reward, s_next,
        terminated, truncated, episode_id
    )

    # Apprentissage après les 5000 premiers pas
    if step >= 5000:
        agent.train(replay_buffer, batch_size)

    s = s_next

    # Fin d'épisode
    if terminated or truncated:
        episode_id += 1
        episodes_finished += 1
        s, info = env.reset()

    # Sauvegarde du checkpoint intermédiaire à 25 000 pas
    if step + 1 == 25000:
        sauvegarder_checkpoint(agent, f"{run_dir}/td3_intermediaire.pt")

    # Sauvegarde du checkpoint final à 50 000 pas
    if step + 1 == 50000:
        sauvegarder_checkpoint(agent, f"{run_dir}/td3_final.pt")
    # Évaluation tous les 5000 pas
    if (step + 1) % 5000 == 0:
        print(f"\n===== ÉVALUATION APRÈS {step + 1} PAS =====")

        retour_moyen = evaluer(agent)

        historique_evaluations.append({
            "step": step + 1,
            "retour_moyen": retour_moyen
        })

        print(f"Temps écoulé : {(time.time() - debut) / 60:.2f} minutes")
# Résultats
print("===== COLLECTE TERMINÉE =====")
print("Transitions collectées :", len(replay_buffer))
print("Épisodes terminés :", episodes_finished)
print("Dernier identifiant d'épisode :", episode_id)


# Sauvegarde de l'historique des évaluations
import csv

with open(f"{run_dir}/evaluations.csv", "w", newline="") as fichier:
    writer = csv.DictWriter(
        fichier,
        fieldnames=["step", "retour_moyen"]
    )
    writer.writeheader()
    writer.writerows(historique_evaluations)

print(f"Historique sauvegardé : {run_dir}/evaluations.csv")

env.close()


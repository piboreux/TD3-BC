# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path
import shutil

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

import gymnasium as gym
import numpy as np
import torch

from src.td3 import TD3

SEED_COLLECTE = 0   # on utilise les checkpoints de la graine 0


def choisir_mode(episode_id):
    if episode_id < 50:
        return "aleatoire"
    if episode_id < 150:
        return "intermediaire"
    return "final"


def charger_agent(chemin):
    agent = TD3()
    checkpoint = torch.load(chemin)
    agent.acteur.load_state_dict(checkpoint["acteur"])
    return agent


def choisir_action(s, mode, agents):
    if mode == "aleatoire":
        u = np.random.uniform(-1, 1)
    else:
        u = agents[mode].select_action(s, noise_std=0.2)
    return u
def collecter_dataset(agents):
    np.random.seed(0)
    torch.manual_seed(0)
    env = gym.make("Pendulum-v1")

    codes = {"aleatoire": 0, "intermediaire": 1, "final": 2}

    liste_s = []
    liste_u = []
    liste_r = []
    liste_s_next = []
    liste_terminated = []
    liste_truncated = []
    liste_episode_id = []
    liste_mode = []

    for episode_id in range(250):
        s, info = env.reset(seed=1000 + episode_id)
        mode = choisir_mode(episode_id)

        while True:
            u = choisir_action(s, mode, agents)             # normalisee et bornee
            a = np.array([2 * u], dtype=np.float32)         # action physique
            s_next, r, terminated, truncated, info = env.step(a)

            liste_s.append(s)
            liste_u.append(float(u))
            liste_r.append(float(r))
            liste_s_next.append(s_next)
            liste_terminated.append(terminated)
            liste_truncated.append(truncated)
            liste_episode_id.append(episode_id)
            liste_mode.append(codes[mode])

            s = s_next
            if terminated or truncated:
                break

    env.close()

    dataset = {
        "s": np.array(liste_s, dtype=float),                                 # [N,3]
        "u": np.array(liste_u, dtype=float).reshape(-1, 1),                  # [N,1]
        "r": np.array(liste_r, dtype=float).reshape(-1, 1),                  # [N,1]
        "s_next": np.array(liste_s_next, dtype=float),                       # [N,3]
        "terminated": np.array(liste_terminated, dtype=float).reshape(-1, 1),
        "truncated": np.array(liste_truncated, dtype=float).reshape(-1, 1),
        "episode_id": np.array(liste_episode_id, dtype=int),                 # [N]
        "mode": np.array(liste_mode, dtype=int),                             # [N]
    }
    return dataset

def separer_episodes():
    np.random.seed(0)

    train_ids = []
    val_ids = []

    for mode in ["aleatoire", "intermediaire", "final"]:
        # les identifiants d'episodes de ce mode
        ids = []
        for episode_id in range(250):
            if choisir_mode(episode_id) == mode:
                ids.append(episode_id)

        np.random.shuffle(ids)

        nb_val = int(0.2 * len(ids))       # 10 ou 20
        val_ids = val_ids + ids[:nb_val]
        train_ids = train_ids + ids[nb_val:]

    train_ids.sort()
    val_ids.sort()
    return np.array(train_ids, dtype=int), np.array(val_ids, dtype=int)
def sauvegarder_dataset(dataset, train_ids, val_ids):
    _os.makedirs("data/checkpoints_collecte", exist_ok=True)

    # copie des checkpoints utilises pour la collecte
    chemin_inter = f"results/seed_{SEED_COLLECTE}/td3_intermediaire.pt"
    chemin_final = f"results/seed_{SEED_COLLECTE}/td3_final.pt"
    shutil.copy(chemin_inter, "data/checkpoints_collecte/td3_intermediaire.pt")
    shutil.copy(chemin_final, "data/checkpoints_collecte/td3_final.pt")

    np.savez(
        "data/data.npz",
        s=dataset["s"],
        u=dataset["u"],
        r=dataset["r"],
        s_next=dataset["s_next"],
        terminated=dataset["terminated"],
        truncated=dataset["truncated"],
        episode_id=dataset["episode_id"],
        mode=dataset["mode"],
        train_ids=train_ids,
        val_ids=val_ids,
        seed_collecte=SEED_COLLECTE,
        graines_reset=np.arange(1000, 1250),
        bruit_collecte=0.2,
        checkpoints=np.array([chemin_inter, chemin_final]),
    )
    print("Dataset sauvegarde : data/data.npz")
if __name__ == "__main__":
    agents = {
        "intermediaire": charger_agent(f"results/seed_{SEED_COLLECTE}/td3_intermediaire.pt"),
        "final": charger_agent(f"results/seed_{SEED_COLLECTE}/td3_final.pt"),
    }

    dataset = collecter_dataset(agents)

    # les formes
    for nom in dataset:
        print(nom, dataset[nom].shape)

    # les verifications du PDF
    print("transitions :", len(dataset["s"]))                    # attendu : 50000
    print("terminated vrai :", dataset["terminated"].sum())      # attendu : 0
    print("truncated vrai :", dataset["truncated"].sum())        # attendu : 250
    print("u min et max :", dataset["u"].min(), dataset["u"].max())   # dans [-1, 1]

    # retour moyen par mode (somme des r sur les 200 pas de chaque episode)
    totaux = {"aleatoire": 0.0, "intermediaire": 0.0, "final": 0.0}
    for episode_id in range(250):
        debut = episode_id * 200
        fin = debut + 200
        totaux[choisir_mode(episode_id)] += dataset["r"][debut:fin].sum()
    print("retour moyen aleatoire :", totaux["aleatoire"] / 50)
    print("retour moyen intermediaire :", totaux["intermediaire"] / 100)
    print("retour moyen final :", totaux["final"] / 100)
        # separation train / validation
    train_ids, val_ids = separer_episodes()
    print("episodes train :", len(train_ids))        # attendu : 200
    print("episodes validation :", len(val_ids))     # attendu : 50

    # aucun episode dans les deux ensembles
    communs = 0
    for e in train_ids:
        if e in val_ids:
            communs = communs + 1
    print("episodes communs :", communs)             # attendu : 0

    # proportions par mode
    for mode in ["aleatoire", "intermediaire", "final"]:
        nb_train = 0
        nb_val = 0
        for e in train_ids:
            if choisir_mode(e) == mode:
                nb_train = nb_train + 1
        for e in val_ids:
            if choisir_mode(e) == mode:
                nb_val = nb_val + 1
        print(mode, "train :", nb_train, "validation :", nb_val)

    # nombre de transitions de chaque partie
    masque_train = np.isin(dataset["episode_id"], train_ids)
    masque_val = np.isin(dataset["episode_id"], val_ids)
    print("transitions train :", masque_train.sum())         # attendu : 40000
    print("transitions validation :", masque_val.sum())      # attendu : 10000
        # sauvegarde : une seule fois
    if _os.path.exists("data/data.npz"):
        print("data/data.npz existe deja : on ne l'ecrase pas")
    else:
        sauvegarder_dataset(dataset, train_ids, val_ids)
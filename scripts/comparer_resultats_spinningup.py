# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)


import sys
import csv
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

# ============================================================
# 1. IMPORT DE L'IMPLEMENTATION OFFICIELLE SPINNING UP
# ============================================================

DOSSIER = _PROJECT_ROOT

sys.path.insert(
    0,
    str(DOSSIER / "references" / "spinningup_adapted")
)

from core_reference import MLPActorCritic


# ============================================================
# 2. CONFIGURATION EXPERIMENTALE
# ============================================================

ENV_NAME = "Pendulum-v1"

SEEDS = [0, 1, 2]
SEEDS_EVALUATION = list(range(100, 110))

TOTAL_STEPS = 50_000
START_STEPS = 5_000

BATCH_SIZE = 128

GAMMA = 0.99
POLYAK = 0.995

ACTOR_LR = 3e-4
CRITIC_LR = 3e-4

POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
EXPLORATION_NOISE = 0.1

POLICY_FREQ = 2

EVALUATION_INTERVAL = 5_000

DOSSIER_RESULTATS = DOSSIER / "results"
DOSSIER_REFERENCE = DOSSIER_RESULTATS / "spinningup_reference"

DOSSIER_REFERENCE.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. ESPACE D'ACTION NORMALISE
# ============================================================

class ActionSpaceNormalisee:
    shape = (1,)
    high = np.array([1.0], dtype=np.float32)


# ============================================================
# 4. EVALUATION D'UNE POLITIQUE
# ============================================================

def evaluer(agent):

    env = gym.make(ENV_NAME)

    retours = []

    for seed in SEEDS_EVALUATION:

        observation, _ = env.reset(seed=seed)

        retour_episode = 0.0
        termine = False

        while not termine:

            observation_tensor = torch.as_tensor(
                observation,
                dtype=torch.float32
            ).reshape(1, 3)

            with torch.no_grad():
                action = agent.pi(observation_tensor).cpu().numpy()[0]

            action = np.clip(action, -1.0, 1.0)

            # Action normalisee [-1, 1] vers action physique [-2, 2]
            action_physique = 2.0 * action

            observation, reward, terminated, truncated, _ = env.step(
                action_physique
            )

            retour_episode += reward

            termine = terminated or truncated

        retours.append(retour_episode)

    env.close()

    return float(np.mean(retours)), retours


# ============================================================
# 5. MISE A JOUR TD3 OFFICIELLE
# ============================================================

def mise_a_jour_td3(
    agent,
    agent_cible,
    optimizer_actor,
    optimizer_critic,
    replay_buffer,
    nombre_updates
):

    # --------------------------------------------------------
    # Echantillonnage du replay buffer
    # --------------------------------------------------------

    indices = np.random.randint(
        0,
        len(replay_buffer),
        size=BATCH_SIZE
    )

    batch = [replay_buffer[i] for i in indices]

    s = torch.as_tensor(
        np.stack([transition[0] for transition in batch]),
        dtype=torch.float32
    )

    u = torch.as_tensor(
        np.stack([transition[1] for transition in batch]),
        dtype=torch.float32
    )

    r = torch.as_tensor(
        np.array([transition[2] for transition in batch]),
        dtype=torch.float32
    )

    s_next = torch.as_tensor(
        np.stack([transition[3] for transition in batch]),
        dtype=torch.float32
    )

    terminated = torch.as_tensor(
        np.array([transition[4] for transition in batch]),
        dtype=torch.float32
    )

    # --------------------------------------------------------
    # CIBLE DE BELLMAN AVEC TARGET POLICY SMOOTHING
    # --------------------------------------------------------

    with torch.no_grad():

        u_next = agent_cible.pi(s_next)

        bruit = torch.randn_like(u_next) * POLICY_NOISE

        bruit = torch.clamp(
            bruit,
            -NOISE_CLIP,
            NOISE_CLIP
        )

        u_next = torch.clamp(
            u_next + bruit,
            -1.0,
            1.0
        )

        q1_next = agent_cible.q1(s_next, u_next)
        q2_next = agent_cible.q2(s_next, u_next)

        q_next = torch.minimum(q1_next, q2_next)

        y = r + GAMMA * (1.0 - terminated) * q_next

    # --------------------------------------------------------
    # MISE A JOUR DES DEUX CRITIQUES
    # --------------------------------------------------------

    q1 = agent.q1(s, u)
    q2 = agent.q2(s, u)

    perte_critique = (
        ((q1 - y) ** 2).mean()
        +
        ((q2 - y) ** 2).mean()
    )

    optimizer_critic.zero_grad()
    perte_critique.backward()
    optimizer_critic.step()

    # --------------------------------------------------------
    # MISE A JOUR DELAYED DE L'ACTEUR
    # --------------------------------------------------------

    nombre_updates += 1

    if nombre_updates % POLICY_FREQ == 0:

        # Gel des gradients des critiques pendant l'acteur
        for param in agent.q1.parameters():
            param.requires_grad = False

        for param in agent.q2.parameters():
            param.requires_grad = False

        perte_acteur = -agent.q1(
            s,
            agent.pi(s)
        ).mean()

        optimizer_actor.zero_grad()
        perte_acteur.backward()
        optimizer_actor.step()

        for param in agent.q1.parameters():
            param.requires_grad = True

        for param in agent.q2.parameters():
            param.requires_grad = True

        # Mise a jour douce des reseaux cibles
        with torch.no_grad():

            for param, param_cible in zip(
                agent.parameters(),
                agent_cible.parameters()
            ):

                param_cible.data.mul_(POLYAK)

                param_cible.data.add_(
                    (1.0 - POLYAK) * param.data
                )

    return nombre_updates


# ============================================================
# 6. ENTRAINEMENT SPINNING UP
# ============================================================

def entrainer_spinningup(seed):

    print("\n" + "=" * 65)
    print(f"ENTRAINEMENT SPINNING UP - SEED {seed}")
    print("=" * 65)

    # Reproductibilite
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make(ENV_NAME)

    observation, _ = env.reset(seed=seed)

    # Reseau officiel
    agent = MLPActorCritic(
        env.observation_space,
        ActionSpaceNormalisee(),
        hidden_sizes=(64, 64),
        activation=nn.ReLU
    )

    agent_cible = copy.deepcopy(agent)

    # Optimiseurs
    optimizer_actor = torch.optim.Adam(
        agent.pi.parameters(),
        lr=ACTOR_LR
    )

    optimizer_critic = torch.optim.Adam(
        list(agent.q1.parameters())
        +
        list(agent.q2.parameters()),
        lr=CRITIC_LR
    )

    replay_buffer = []

    nombre_updates = 0

    historique = []

    # --------------------------------------------------------
    # BOUCLE D'ENTRAINEMENT
    # --------------------------------------------------------

    for step in range(TOTAL_STEPS):

        # Phase initiale : actions aleatoires
        if step < START_STEPS:

            action = np.random.uniform(
                -1.0,
                1.0,
                size=(1,)
            ).astype(np.float32)

        # Ensuite : acteur + bruit d'exploration
        else:

            observation_tensor = torch.as_tensor(
                observation,
                dtype=torch.float32
            ).reshape(1, 3)

            with torch.no_grad():

                action = agent.pi(
                    observation_tensor
                ).cpu().numpy()[0]

                bruit = (
                    torch.randn_like(
                        torch.as_tensor(action)
                    ).numpy()
                    * EXPLORATION_NOISE
                )

            action = np.clip(
                action + bruit,
                -1.0,
                1.0
            ).astype(np.float32)

        # Conversion vers l'action physique
        action_physique = 2.0 * action

        observation_suivante, reward, terminated, truncated, _ = (
            env.step(action_physique)
        )

        # Le masque Bellman utilise uniquement terminated
        replay_buffer.append((
            observation.copy(),
            action.copy(),
            float(reward),
            observation_suivante.copy(),
            float(terminated)
        ))

        # Apprentissage apres les 5000 premiers pas
        if step >= START_STEPS:

            nombre_updates = mise_a_jour_td3(
                agent,
                agent_cible,
                optimizer_actor,
                optimizer_critic,
                replay_buffer,
                nombre_updates
            )

        # Gestion des fins d'episode
        if terminated or truncated:

            observation, _ = env.reset()

        else:

            observation = observation_suivante

        # ----------------------------------------------------
        # EVALUATION PERIODIQUE
        # ----------------------------------------------------

        if (step + 1) % EVALUATION_INTERVAL == 0:

            retour_moyen, retours = evaluer(agent)

            nombre_pas = step + 1

            historique.append({
                "step": nombre_pas,
                "retour_moyen": retour_moyen
            })

            print(
                f"Step {nombre_pas:6d} | "
                f"Retour moyen : {retour_moyen:10.2f}"
            )

    env.close()

    # --------------------------------------------------------
    # SAUVEGARDE
    # --------------------------------------------------------

    dossier_seed = DOSSIER_REFERENCE / f"seed_{seed}"

    dossier_seed.mkdir(parents=True, exist_ok=True)

    with open(
        dossier_seed / "evaluations.csv",
        "w",
        newline=""
    ) as fichier:

        writer = csv.DictWriter(
            fichier,
            fieldnames=["step", "retour_moyen"]
        )

        writer.writeheader()
        writer.writerows(historique)

    torch.save(
        agent.state_dict(),
        dossier_seed / "acteur_critique_final.pt"
    )

    return historique


# ============================================================
# 7. LECTURE DES RESULTATS DE NOTRE TD3
# ============================================================

def lire_resultats_td3(seed):

    chemin = (
        DOSSIER_RESULTATS
        / f"seed_{seed}"
        / "evaluations.csv"
    )

    if not chemin.exists():

        raise FileNotFoundError(
            f"Fichier de resultats introuvable : {chemin}"
        )

    with open(chemin, newline="") as fichier:

        reader = csv.DictReader(fichier)

        return {
            int(row["step"]): float(row["retour_moyen"])
            for row in reader
        }


def lire_resultats_spinningup(seed):

    chemin = (
        DOSSIER_REFERENCE
        / f"seed_{seed}"
        / "evaluations.csv"
    )

    with open(chemin, newline="") as fichier:

        reader = csv.DictReader(fichier)

        return {
            int(row["step"]): float(row["retour_moyen"])
            for row in reader
        }


# ============================================================
# 8. COMPARAISON FINALE
# ============================================================

def comparer_resultats():

    print("\n\n")
    print("=" * 75)
    print("COMPARAISON TD3 PERSONNEL VS SPINNING UP")
    print("=" * 75)

    resultats_td3 = {}
    resultats_spinningup = {}

    for seed in SEEDS:

        resultats_td3[seed] = lire_resultats_td3(seed)

        resultats_spinningup[seed] = (
            lire_resultats_spinningup(seed)
        )

    print(
        f"\n{'Seed':<8}"
        f"{'Step':<10}"
        f"{'Notre TD3':>15}"
        f"{'Spinning Up':>15}"
        f"{'Difference':>15}"
    )

    print("-" * 75)

    for seed in SEEDS:

        for step in sorted(resultats_td3[seed]):

            if step not in resultats_spinningup[seed]:
                continue

            valeur_td3 = resultats_td3[seed][step]

            valeur_sp = resultats_spinningup[seed][step]

            difference = valeur_td3 - valeur_sp

            print(
                f"{seed:<8}"
                f"{step:<10}"
                f"{valeur_td3:>15.2f}"
                f"{valeur_sp:>15.2f}"
                f"{difference:>15.2f}"
            )

    # --------------------------------------------------------
    # MOYENNES FINALES SUR LES TROIS SEEDS
    # --------------------------------------------------------

    valeurs_td3 = []
    valeurs_sp = []

    for seed in SEEDS:

        step_final = TOTAL_STEPS

        valeurs_td3.append(
            resultats_td3[seed][step_final]
        )

        valeurs_sp.append(
            resultats_spinningup[seed][step_final]
        )

    moyenne_td3 = np.mean(valeurs_td3)
    ecart_td3 = np.std(valeurs_td3, ddof=1)

    moyenne_sp = np.mean(valeurs_sp)
    ecart_sp = np.std(valeurs_sp, ddof=1)

    print("\n" + "=" * 75)
    print("BILAN FINAL")
    print("=" * 75)

    print(
        f"Notre TD3       : {moyenne_td3:.2f} "
        f"+/- {ecart_td3:.2f}"
    )

    print(
        f"Spinning Up     : {moyenne_sp:.2f} "
        f"+/- {ecart_sp:.2f}"
    )

    print(
        f"Difference      : {moyenne_td3 - moyenne_sp:.2f}"
    )

    print("=" * 75)


# ============================================================
# 9. PROGRAMME PRINCIPAL
# ============================================================

if __name__ == "__main__":

    print("COMPARAISON TD3 / SPINNING UP")
    print("Environnement :", ENV_NAME)
    print("Nombre de pas :", TOTAL_STEPS)
    print("Seeds :", SEEDS)

    # Entrainement de la reference officielle
    for seed in SEEDS:

        entrainer_spinningup(seed)

    # Comparaison avec les anciens resultats TD3
    comparer_resultats()

    print("\nComparaison terminee !")

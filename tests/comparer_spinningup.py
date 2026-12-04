# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)


import sys
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

from src.reseaux import Acteur, Critique
from src.td3 import (
    ajouter_bruit_borne,
    calculer_cible,
    calculer_perte_critique,
    calculer_perte_acteur
)

sys.path.insert(0, str(_PROJECT_ROOT / "references" / "spinningup_adapted"))
from core_reference import MLPActorCritic, count_vars


# ============================================================
# 1. INITIALISATION DES RESEAUX
# ============================================================

acteur = Acteur()
critique1 = Critique()
critique2 = Critique()

env = gym.make("Pendulum-v1")


class ActionSpaceNormalisee:
    shape = (1,)
    high = np.array([1.0], dtype=np.float32)


officiel = MLPActorCritic(
    env.observation_space,
    ActionSpaceNormalisee(),
    hidden_sizes=(64, 64),
    activation=nn.ReLU
)


# ============================================================
# 2. COMPARAISON DU NOMBRE DE PARAMETRES
# ============================================================

print("===== NOMBRE DE PARAMETRES =====")

nb_acteur = sum(p.numel() for p in acteur.parameters())
nb_acteur_officiel = count_vars(officiel.pi)

nb_critique = sum(p.numel() for p in critique1.parameters())
nb_critique_officiel = count_vars(officiel.q1)

print("Notre acteur :", nb_acteur)
print("Acteur officiel :", nb_acteur_officiel)
print("Notre critique :", nb_critique)
print("Critique officielle :", nb_critique_officiel)

assert nb_acteur == nb_acteur_officiel
assert nb_critique == nb_critique_officiel

print("\nArchitectures compatibles !")


# ============================================================
# 3. COPIE DES POIDS DANS LES RESEAUX OFFICIELS
# ============================================================

for i in range(3):
    officiel.pi.pi[2 * i].weight.data.copy_(
        getattr(acteur, f"couche{i+1}").weight.data
    )
    officiel.pi.pi[2 * i].bias.data.copy_(
        getattr(acteur, f"couche{i+1}").bias.data
    )

for i in range(3):
    officiel.q1.q[2 * i].weight.data.copy_(
        getattr(critique1, f"couche{i+1}").weight.data
    )
    officiel.q1.q[2 * i].bias.data.copy_(
        getattr(critique1, f"couche{i+1}").bias.data
    )


# ============================================================
# 4. COMPARAISON DES SORTIES DES RESEAUX
# ============================================================

s = torch.randn(10, 3)
u = torch.rand(10, 1) * 2 - 1

with torch.no_grad():
    u_nous = acteur(s)
    u_officiel = officiel.pi(s)

    q_nous = critique1(s, u)
    q_officiel = officiel.q1(s, u)

erreur_acteur = (u_nous - u_officiel).abs().max().item()

q_officiel = q_officiel.reshape(-1, 1)
erreur_critique = (q_nous - q_officiel).abs().max().item()

print("\n===== COMPARAISON DES SORTIES =====")
print("Erreur maximale acteur :", erreur_acteur)
print("Erreur maximale critique :", erreur_critique)

assert torch.allclose(u_nous, u_officiel, atol=1e-7)
assert torch.allclose(q_nous, q_officiel, atol=1e-7)

print("\nLes sorties des deux implémentations sont identiques !")


# ============================================================
# 5. TESTS MATHEMATIQUES TD3
# ============================================================

print("\n===== TESTS MATHEMATIQUES TD3 =====")


# ------------------------------------------------------------
# TEST 1 : Bruit sur l'action cible
# ------------------------------------------------------------

u_next = torch.tensor([[0.9], [-0.9]])
bruit = torch.tensor([[0.4], [-0.4]])

u_next_bruite = ajouter_bruit_borne(
    u_next,
    bruit,
    noise_clip=0.2
)

u_attendu = torch.tensor([[1.0], [-1.0]])

print("\nTest 1 - Bruit sur l'action cible")
print("Résultat obtenu :", u_next_bruite)
print("Résultat attendu :", u_attendu)

assert torch.allclose(u_next_bruite, u_attendu)

print("Test 1 réussi !")


# ------------------------------------------------------------
# TEST 2 : Cible de Bellman
# ------------------------------------------------------------

r = torch.tensor([[1.0], [0.5]])
terminated = torch.tensor([[0.0], [1.0]])

q1_next = torch.tensor([[2.0], [3.0]])
q2_next = torch.tensor([[3.0], [4.0]])

y = calculer_cible(
    r,
    terminated,
    q1_next,
    q2_next,
    gamma=0.9
)

y_attendu = torch.tensor([[2.8], [0.5]])

print("\nTest 2 - Cible de Bellman")
print("Résultat obtenu :", y)
print("Résultat attendu :", y_attendu)

assert torch.allclose(y, y_attendu)

print("Test 2 réussi !")


# ------------------------------------------------------------
# TEST 3 : Perte des deux critiques
# ------------------------------------------------------------

q1 = torch.tensor([[1.0], [2.0]])
q2 = torch.tensor([[1.5], [2.5]])
y = torch.tensor([[1.0], [1.0]])

perte = calculer_perte_critique(q1, q2, y)

perte_attendue = torch.tensor(1.75)

print("\nTest 3 - Perte des deux critiques")
print("Résultat obtenu :", perte)
print("Résultat attendu :", perte_attendue)

assert torch.allclose(perte, perte_attendue)

print("Test 3 réussi !")


# ------------------------------------------------------------
# TEST 4 : Perte de l'acteur
# ------------------------------------------------------------

q_pi = torch.tensor([[1.0], [3.0]])

perte_acteur = calculer_perte_acteur(q_pi)

perte_acteur_attendue = torch.tensor(-2.0)

print("\nTest 4 - Perte de l'acteur")
print("Résultat obtenu :", perte_acteur)
print("Résultat attendu :", perte_acteur_attendue)

assert torch.allclose(perte_acteur, perte_acteur_attendue)

print("Test 4 réussi !")


# ============================================================
# 6. RESULTAT FINAL
# ============================================================

print("\n==========================================")
print("TOUS LES TESTS ONT ETE REUSSIS !")
print("==========================================")

env.close()

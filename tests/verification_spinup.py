# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

################ IA #################
import torch

from src.td3 import (
    TD3,
    ajouter_bruit_borne,
    calculer_cible,
    calculer_perte_critique,
    calculer_perte_acteur,
)

torch.manual_seed(42)

agent = TD3()
batch_size = 128

# Batch artificiel identique pour les deux implémentations
s = torch.randn(batch_size, 3)
u = torch.rand(batch_size, 1) * 2 - 1
r = torch.randn(batch_size, 1)
s_next = torch.randn(batch_size, 3)
d = torch.randint(0, 2, (batch_size, 1)).float()

# Bruit généré une seule fois pour les deux calculs
bruit = torch.randn(batch_size, 1) * agent.policy_noise

# ==================================================
# 1. Calculs de ton implémentation
# ==================================================

u_next_local = agent.acteur_cible(s_next).detach()
u_next_local = ajouter_bruit_borne(
    u_next_local, bruit, agent.noise_clip
)

q1_next_local = agent.critique1_cible(s_next, u_next_local)
q2_next_local = agent.critique2_cible(s_next, u_next_local)

y_local = calculer_cible(
    r, d, q1_next_local, q2_next_local, agent.gamma
)

q1_local = agent.critique1(s, u)
q2_local = agent.critique2(s, u)

loss_critic_local = calculer_perte_critique(
    q1_local, q2_local, y_local
)

q_pi_local = agent.critique1(s, agent.acteur(s))
loss_actor_local = calculer_perte_acteur(q_pi_local)

# ==================================================
# 2. Calculs indépendants selon Spinning Up
# ==================================================

with torch.no_grad():
    pi_target = agent.acteur_cible(s_next)

    epsilon = torch.clamp(
        bruit, -agent.noise_clip, agent.noise_clip
    )

    action_target = torch.clamp(
        pi_target + epsilon, -1, 1
    )

    q1_target = agent.critique1_cible(s_next, action_target)
    q2_target = agent.critique2_cible(s_next, action_target)

    q_target = torch.minimum(q1_target, q2_target)
    backup = r + agent.gamma * (1 - d) * q_target

q1_reference = agent.critique1(s, u)
q2_reference = agent.critique2(s, u)

loss_q1 = ((q1_reference - backup) ** 2).mean()
loss_q2 = ((q2_reference - backup) ** 2).mean()
loss_critic_reference = loss_q1 + loss_q2

q_pi_reference = agent.critique1(s, agent.acteur(s))
loss_actor_reference = -q_pi_reference.mean()

# ==================================================
# 3. Comparaison
# ==================================================

comparaisons = {
    "Action cible": (u_next_local, action_target),
    "Cible Bellman y": (y_local, backup),
    "Critique Q1": (q1_local, q1_reference),
    "Critique Q2": (q2_local, q2_reference),
    "Perte critiques": (loss_critic_local, loss_critic_reference),
    "Perte acteur": (loss_actor_local, loss_actor_reference),
}

print("\n===== COMPARAISON TD3 / SPINNING UP =====")

for nom, (local, reference) in comparaisons.items():
    difference = torch.max(torch.abs(local - reference)).item()
    print(f"{nom:20s} : différence maximale = {difference:.10f}")

    torch.testing.assert_close(local, reference)

print("\nSUCCÈS : tous les calculs correspondent.")

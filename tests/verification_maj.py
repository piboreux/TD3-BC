# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

################ IA #################
import copy
import torch

from src.td3 import TD3


torch.manual_seed(42)

# Batch fixe pour que les deux implémentations utilisent
# exactement les mêmes transitions.
batch_size = 128

batch = {
    "s": torch.randn(batch_size, 3),
    "u": torch.rand(batch_size, 1) * 2 - 1,
    "r": torch.randn(batch_size, 1),
    "s_next": torch.randn(batch_size, 3),
    "terminated": torch.randint(0, 2, (batch_size, 1)).float(),
}

class BufferFixe:
    def sample(self, batch_size):
        return batch


classique = TD3()
reference = copy.deepcopy(classique)

buffer = BufferFixe()


def mise_a_jour_reference(agent):
    s = batch["s"]
    u = batch["u"]
    r = batch["r"]
    s_next = batch["s_next"]
    d = batch["terminated"]

    # 1. Calcul de la cible
    with torch.no_grad():
        u_next = agent.acteur_cible(s_next)

        bruit = torch.randn_like(u_next) * agent.policy_noise
        bruit = torch.clamp(
            bruit, -agent.noise_clip, agent.noise_clip
        )
        u_next = torch.clamp(u_next + bruit, -1, 1)

        q1_next = agent.critique1_cible(s_next, u_next)
        q2_next = agent.critique2_cible(s_next, u_next)

        y = r + agent.gamma * (1 - d) * torch.minimum(
            q1_next, q2_next
        )

    # 2. Mise à jour des deux critiques
    q1 = agent.critique1(s, u)
    q2 = agent.critique2(s, u)

    perte = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()

    agent.optimizer_critic.zero_grad()
    perte.backward()
    agent.optimizer_critic.step()

    # 3. Mise à jour retardée de l'acteur
    agent.nb_pas += 1

    if agent.nb_pas % agent.policy_freq == 0:
        q_pi = agent.critique1(s, agent.acteur(s))
        perte_acteur = -q_pi.mean()

        agent.optimizer_actor.zero_grad()
        perte_acteur.backward()
        agent.optimizer_actor.step()

        # 4. Mise à jour douce des réseaux cibles
        with torch.no_grad():
            for reseau, cible in [
                (agent.acteur, agent.acteur_cible),
                (agent.critique1, agent.critique1_cible),
                (agent.critique2, agent.critique2_cible),
            ]:
                for p, p_cible in zip(
                    reseau.parameters(), cible.parameters()
                ):
                    p_cible.mul_(1 - agent.tau).add_(
                        p, alpha=agent.tau
                    )


def difference_max(reseau1, reseau2):
    return max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(
            reseau1.parameters(), reseau2.parameters()
        )
    )


reseaux = [
    ("Acteur", "acteur"),
    ("Critique 1", "critique1"),
    ("Critique 2", "critique2"),
    ("Acteur cible", "acteur_cible"),
    ("Critique 1 cible", "critique1_cible"),
    ("Critique 2 cible", "critique2_cible"),
]

for numero in range(1, 3):
    # Même bruit aléatoire dans les deux implémentations
    graine = 100 + numero

    torch.manual_seed(graine)
    classique.train(buffer, batch_size)

    torch.manual_seed(graine)
    mise_a_jour_reference(reference)

    print(f"\n===== APRÈS L'APPEL {numero} =====")

    for nom, attribut in reseaux:
        diff = difference_max(
            getattr(classique, attribut),
            getattr(reference, attribut)
        )

        print(f"{nom:20s}: différence maximale = {diff:.10f}")

        torch.testing.assert_close(
            list(getattr(classique, attribut).parameters()),
            list(getattr(reference, attribut).parameters()),
        )

    assert classique.nb_pas == reference.nb_pas

print("\nSUCCÈS : toutes les mises à jour correspondent.")

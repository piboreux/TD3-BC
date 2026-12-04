# Replay buffer = mémoire dans laquelle l'agent stocke ses transitions (s, u, r, s_next, terminated, truncated, episode_id) 
"""
s = état actuel
u = action effectuée
r = récompense reçue
s_next = état suivant
terminated = épisode terminé naturellement (True) 
truncated = épisode interrompu (True)
episode_id = id de l'épisode

    WORKFLOW: 
1/ Agent produit une transition
2/ L'ajoute au replay buffer
3/ Échantillonne un batch de transitions du replay buffer
4/ Envoie le batch aux réseaux TD3 pour l'entraînement
"""
# CHANGER vers échanillonage avec remise ?

import random
import torch
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity) #buffer deque donc ajouter quand rempli supp l'ancien 

    def add(self, s, u, r, s_next, terminated, truncated, episode_id):
        transition = (
            #on convertit tout en tenseur torch de bonne taille
            torch.as_tensor(s, dtype=torch.float32).reshape(3),
            torch.as_tensor(u, dtype=torch.float32).reshape(1),
            torch.as_tensor(r, dtype=torch.float32).reshape(1),
            torch.as_tensor(s_next, dtype=torch.float32).reshape(3),
            bool(terminated),
            bool(truncated),
            int(episode_id)
        )

        self.buffer.append(transition)

    def sample(self, batch_size): #tire aléaoirement un ensemble de transi. dans le buffer e les regroupe dans un batch 
        batch = random.sample(self.buffer, batch_size)

        #passer de [(transition1), (transition2), ...] à s =(S1, S2, ...), u=(U1, U2, ...), r=(R1, R2, ...), s_next=(S_next1, S_next2, ...), terminated=(T1, T2, ...), truncated=(Tr1, Tr2, ...), episode_id=(E1, E2, ...)
        s, u, r, s_next, terminated, truncated, episode_id = zip(*batch)

        #on retourne dans un dico
        return {
            "s": torch.stack(s),
            "u": torch.stack(u),
            "r": torch.stack(r),
            "s_next": torch.stack(s_next),
            "terminated": torch.tensor(terminated, dtype=torch.float32).reshape(-1, 1),
            "truncated": torch.tensor(truncated, dtype=torch.float32).reshape(-1, 1),
            "episode_id": torch.tensor(episode_id, dtype=torch.long)
        }
        # pour un batch de taille B on a s --> [B, 3], u --> [B, 1], r --> [B, 1], s_next --> [B, 3]

    def __len__(self):
        """
        retourne le nombre de transitions dans le buffer 
        """
        return len(self.buffer)

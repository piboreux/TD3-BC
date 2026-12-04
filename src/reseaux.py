import torch
import torch.nn as nn #neural networks


class Acteur(nn.Module): #nn.Module = classe de base de ous les réseaux de neurones Pytorch
    #Acteur est un réseau Pyorch qui hérite de nn.Module
    def __init__(self):
        """
        quand on init un acteur, 3 couches se créent:
        - couche1 : 3 entrées, 64 sorties
        - couche2 : 64 entrées, 64 sorties
        - couche3 : 64 entrées, 1 sortie
        Chaque couche contient une matrice de poids W
        de taille (nb_sorties, nb_entrées) et
        un vecteur de biais b de taille (nb_sorties)
        """
        # --> voir image/NN_ex1.png
        super().__init__()
        self.couche1 = nn.Linear(3, 64)
        self.couche2 = nn.Linear(64, 64)
        self.couche3 = nn.Linear(64, 1)

    def forward(self, s):
        x = torch.relu(self.couche1(s)) #ReLU remplace chaque négatif par 0
        x = torch.relu(self.couche2(x)) 
        # ReLU ajoute de la non-linéarité, sinon le réseau serait juste une combinaison linéaire des entrées
        u = torch.tanh(self.couche3(x)) #Tanh écrase les valeurs entre -1 et 1
        return u
    """
    ### UILISATION:
    acteur = Acteur()          # appelle __init__ : crée les couches
    s = torch.randn(5, 3)      # 5 etats au hasard (un batch de taille 5)
    u = acteur(s)              # appelle forward automatiquement
    print(u.shape)             # torch.Size([5, 1])
    """

class Critique(nn.Module):
    def __init__(self):
        super().__init__()
        self.couche1 = nn.Linear(4, 64)
        self.couche2 = nn.Linear(64, 64)
        self.couche3 = nn.Linear(64, 1)

    def forward(self, s, u):
        x = torch.cat([s, u], dim=1)   #concatène s et u  (4 entrées)
        x = torch.relu(self.couche1(x))
        x = torch.relu(self.couche2(x))
        q = self.couche3(x)
        return q


def copier_acteur(acteur):
    copie = Acteur()
    copie.load_state_dict(acteur.state_dict()) #copie les poids et biais de acteur dans copie
    for p in copie.parameters(): #on parcourt les poids de la copie
        p.requires_grad = False #permet d'empêcher la mise à jour des poids de la copie lors de l'optimisation
    return copie


def copier_critique(critique):
    copie = Critique()
    copie.load_state_dict(critique.state_dict())
    for p in copie.parameters(): 
        p.requires_grad = False 
    return copie
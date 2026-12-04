import torch
import torch.nn as nn
from .reseaux import Acteur, Critique, copier_acteur, copier_critique

class TD3:
    def __init__(self):
        #3 Réseaux principaux
        self.acteur = Acteur()
        self.critique1 = Critique()
        self.critique2 = Critique()

        #3 Réseaux cibles
        self.acteur_cible = copier_acteur(self.acteur)
        self.critique1_cible = copier_critique(self.critique1)
        self.critique2_cible = copier_critique(self.critique2)

        #2 optimisateurs
        self.optimizer_actor = torch.optim.Adam(  #pour mettre à jour les poids
            self.acteur.parameters(),
            lr=3e-4 # learning rate
        )
        self.optimizer_critic = torch.optim.Adam(
            list(self.critique1.parameters()) + list(self.critique2.parameters()),
            lr=3e-4
        )
        # HYPERPARAMÈTRES
        self.gamma = 0.99 #importance récompenses futures
        self.tau = 0.005 #vitesse de MAJ des réseaux cibles
        self.policy_noise = 0.2 #écart type du bruit ajouté à l'action cible
        self.noise_clip = 0.5 #limite du bruit ajouté
        self.policy_freq = 2 #fréquence des MAJ de l'acteur
        self.nb_pas = 0   # compte les appels a train    
    
    def select_action(self, s, noise_std=0.1):
        s = torch.as_tensor(s, dtype=torch.float32).reshape(1, 3)
        u = self.acteur(s).detach() # A FAIRE EVOLUER EN NOGRAD pour efficacité

        if noise_std > 0:
            bruit = torch.randn_like(u) * noise_std
            u = u + bruit

        u = torch.clamp(u, -1, 1)
        return u.item()
    
    def train(self, replay_buffer, batch_size):
        #BLOC 1: Récupérer un batch de transitions
        batch = replay_buffer.sample(batch_size)

        #Extraire les éléments du batch
        s = batch["s"]
        u = batch["u"]
        r = batch["r"]
        s_next = batch["s_next"]
        terminated = batch["terminated"]
        
        #BLOC 2: action cible bruitee
        #acteur cible propose une action pour l'etat suivant
        u_next = self.acteur_cible.forward(s_next).detach() # le detach empeche le calcul du gradient pour l'aceur cible (pas forcément utile vu qu'on a mis les poids à false dans copier_acteur) -- > # A FAIRE EVOLUER EN NOGRAD pour efficacité
        #on fabrique un bruit puis on le borne a +-0.5
        bruit = torch.randn_like(u_next) * self.policy_noise #rand_like donne un tenseur random de même forme que u_next puis on borne avec l'hyperparam de bruit policy_noise
        #bruit = torch.clamp(bruit,-self.noise_clip, self.noise_clip) #on transforme le bruit en bornant entre -noise_clip et +noise_clip
        #on ajoute le bruit- on borne l'action a [-1, 1]
        #u_next = torch.clamp(u_next+ bruit, -1, 1)
        u_next = ajouter_bruit_borne(u_next, bruit, self.noise_clip)

        #BLOC 3: calcul de la cible y
        #y = r+ self.gamma * (1-terminated) * torch.minimum(self.critique1_cible.forward(s_next, u_next).detach(), self.critique2_cible.forward(s_next, u_next).detach()) 
        q1_next = self.critique1_cible.forward(s_next, u_next)   
        q2_next = self.critique2_cible.forward(s_next, u_next)   
        y = calculer_cible(r, terminated, q1_next, q2_next, self.gamma)
        y = y.detach() # A FAIRE EVOLUER EN NOGRAD pour efficacité


        #BLOC 4: perte des critiques + MAJ des critiques
        #L_Q = somme(moyenne((Qi(s,u) - y)^2)) (Qi = valeur du critique i pour l'état s et l'action u)
        q1 = self.critique1.forward(s, u)    # prediction du critique 1, [B,1]
        q2 = self.critique2.forward(s, u)    # prediction du critique 2, [B,1]
        perte_critique = calculer_perte_critique(q1, q2, y)

        self.optimizer_critic.zero_grad() # on efface les anciens gradiens
        perte_critique.backward() # on calcule le gradient de la pere selon le poids des 2 criotiques 
        self.optimizer_critic.step() #Adam modif les poids des critiques selon le gradient

        #BLOC 5: MAJ acteur (une fois sur deux) --> enlever le calcul des gradient du critique 1 pour améliorer l'efficacité (calcul intutile)
        self.nb_pas = self.nb_pas + 1

        if self.nb_pas % self.policy_freq == 0:
            u_pi = self.acteur.forward(s)                  # action proposee par l'aceur
            q_pi = self.critique1.forward(s, u_pi)         # valeur de cette action

            perte_acteur = calculer_perte_acteur(q_pi)

            self.optimizer_actor.zero_grad()
            perte_acteur.backward()
            self.optimizer_actor.step()

            #BLOC 6 : mise a jour douce des trois cibles
            mise_a_jour_douce(self.acteur, self.acteur_cible, self.tau)
            mise_a_jour_douce(self.critique1, self.critique1_cible, self.tau)
            mise_a_jour_douce(self.critique2, self.critique2_cible, self.tau)


def ajouter_bruit_borne(u_next, bruit, noise_clip):
    bruit = torch.clamp(bruit, -noise_clip, noise_clip)
    u_next = torch.clamp(u_next + bruit, -1, 1)
    return u_next


def calculer_cible(r, d, q1_next, q2_next, gamma):
    q_next =torch.minimum(q1_next, q2_next)   # minimum element par element
    y = r+ gamma * (1- d) * q_next
    return y


def calculer_perte_critique(q1, q2, y):
    erreur1 = (q1- y)**2
    erreur2 = (q2- y)**2
    perte = erreur1.mean()+ erreur2.mean()
    return perte


def calculer_perte_acteur(q_pi):
    perte = -q_pi.mean() #q_pi = Q de l'action proposée par l'acteur, on prend ici sa moyenne puis * -1
    #- car minimiser -Q = maximiser Q (ici on maximise la valeur)
    return perte


def mise_a_jour_douce(reseau, reseau_cible, tau):
    poids = list(reseau.parameters())
    poids_cible = list(reseau_cible.parameters())

    for i in range(len(poids)): #pour chaque poids:
        # tau * poids_réseau + (1-tau) * pods_cible
        nouveau = tau * poids[i].data + (1 - tau) * poids_cible[i].data
        poids_cible[i].data = nouveau

if __name__ == "__main__":
    agent = TD3()

    print(agent.acteur)
    print(agent.critique1)
    print(agent.critique2)
    s = [0.5, 0.5, 0.2]

    for i in range(10):
        u = agent.select_action(s)
        print(f"Action {i+1} : {u:.4f}")

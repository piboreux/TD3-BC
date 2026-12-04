# Configuration des chemins du projet
import os as _os
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_PROJECT_ROOT))
_os.chdir(_PROJECT_ROOT)

import torch
import torch.nn as nn
from src.reseaux import Acteur, Critique, copier_acteur, copier_critique
from src.replay_buffer import ReplayBuffer
from src.td3 import TD3, calculer_cible, calculer_perte_critique, calculer_perte_acteur, mise_a_jour_douce, ajouter_bruit_borne
def test(nom, fonction):
    try:
        fonction()
        print(f"[OK]     {nom}")
    except Exception as e:
        print(f"[ERREUR] {nom} : {e}")


acteur = Acteur()
critique1 = Critique()
critique2 = Critique()

acteur_cible = copier_acteur(acteur)
critique1_cible = copier_critique(critique1)
critique2_cible = copier_critique(critique2)

s = torch.randn(5, 3) # 5 états random dans un batch (liste)
u = acteur(s) # action choisie par l'acteur pour chaque état
q = critique1(s, u) # valeur de la fonction de valeur pour chaque état et son action

buffer = ReplayBuffer(capacity=1000)

#Test 1: format des sorties
def test_format():
    assert u.shape == (5, 1)
    assert q.shape == (5, 1)
test("Format des sorties", test_format)


#Test 2: copies identiques
def test_copies():
    assert (acteur(s) - acteur_cible(s)).abs().max() < 1e-6
    assert (critique1(s, u) - critique1_cible(s, u)).abs().max() < 1e-6
    assert (critique2(s, u) - critique2_cible(s, u)).abs().max() < 1e-6
test("Copies identiques", test_copies)


#Test 3: deux critiques différents
def test_critiques():
    assert (critique1(s, u) - critique2(s, u)).abs().max() > 0
    assert any(
        not torch.equal(p1, p2)
        for p1, p2 in zip(critique1.parameters(), critique2.parameters())
    )
test("Deux critiques différents", test_critiques)

#Test 4: buffer add et sample
def test_buffer():
    # on ajoute 10 transi aléatoires
    for i in range(10):
        buffer.add(
            s=torch.randn(3),
            u=torch.randn(1),
            r=torch.randn(1),
            s_next=torch.randn(3),
            terminated=False,
            truncated=False,
            episode_id=i
        )
    #on échantillone le buffer --> batch de 5 transi
    batch = buffer.sample(batch_size=5)
    assert batch["s"].shape == (5, 3)
    assert batch["u"].shape == (5, 1)
    assert batch["r"].shape == (5, 1)
    assert batch["s_next"].shape == (5, 3)
    assert batch["terminated"].shape == (5, 1)
    assert batch["truncated"].shape == (5, 1)
    assert batch["episode_id"].shape == (5, )
    
test("Buffer add et sample", test_buffer)

#Test 5: cible y (chiffres du PDF)
def test_cible_y():
    r = torch.tensor([[1.0], [0.5]])
    d = torch.tensor([[0.0], [1.0]])
    q1_next = torch.tensor([[2.0], [10.0]])
    q2_next = torch.tensor([[3.0], [8.0]])

    y = calculer_cible(r, d, q1_next, q2_next, 0.9)
    # y = 1 + 0,9 × 1 × 2 = 2,8
    # y = 0,5 + 0,9 × 0 × 8 = 0,5
    attendu = torch.tensor([[2.8], [0.5]])
    assert y.shape == (2, 1)
    assert (y - attendu).abs().max() < 1e-6
test("Cible y", test_cible_y)

#Test 6: perte des critiques (chiffres du PDF)
def test_perte_critique():
    q1 = torch.tensor([[2.0], [0.0]])
    q2 = torch.tensor([[3.0], [1.0]])
    y = torch.tensor([[2.8], [0.5]])

    perte = calculer_perte_critique(q1, q2, y)
    #Q1 = ((2 - 2,8)² + (0 - 0,5)²) / 2 = (0,64 + 0,25) / 2 = 0,445
    #Q2 = ((3 - 2,8)² + (1 - 0,5)²) / 2 = (0,04 + 0,25) / 2 = 0,145
    #perte = 0,445 + 0,145 = 0,59
    assert abs(perte.item() - 0.59) < 1e-6
test("Perte des critiques", test_perte_critique)

#Test 7: perte de l'acteur
def test_perte_acteur():
    q_pi = torch.tensor([[1.0], [3.0]]) # moyenne de 1 e 3 = 2
    perte = calculer_perte_acteur(q_pi)
    assert abs(perte.item() - (-2.0)) < 1e-6
test("Perte de l'acteur", test_perte_acteur)


#Test 8: l'acteur n'est mis a jour qu'un pas sur deux
def test_acteur_retarde():
    agent = TD3()
    buffer = ReplayBuffer(capacity=1000)
    for i in range(50):
        buffer.add(
            s=torch.randn(3), #randn = gauss en float
            u=torch.rand(1) * 2 - 1, #rand = uniforme enre 0 et 1 en float --> on veut action bornées entre -1 e 1
            r=torch.randn(1),
            s_next=torch.randn(3),
            terminated=False,
            truncated=False,
            episode_id=0
        )

    poids_avant = agent.acteur.couche1.weight.detach().clone()
    agent.train(buffer, 32)   #pas 1: critiques seuls
    assert torch.equal(poids_avant, agent.acteur.couche1.weight)
    poids_avant = agent.acteur.couche1.weight.detach().clone()
    agent.train(buffer, 32)   #pas 2: l'acteur bouge
    assert not torch.equal(poids_avant, agent.acteur.couche1.weight)
    poids_avant = agent.acteur.couche1.weight.detach().clone()
    agent.train(buffer, 32)   #pas 3: critiques seuls
    assert torch.equal(poids_avant, agent.acteur.couche1.weight)
    poids_avant = agent.acteur.couche1.weight.detach().clone()
    agent.train(buffer, 32)   #pas 4: l'acteur bouge
    assert not torch.equal(poids_avant, agent.acteur.couche1.weight)
test("Acteur mis a jour un pas sur deux", test_acteur_retarde)

#Test 9: mise a jour douce (chiffres du PDF)
def test_mise_a_jour_douce():
    principal = nn.Linear(1, 1)
    cible = nn.Linear(1, 1)
    principal.weight.data = torch.tensor([[2.0]])
    cible.weight.data = torch.tensor([[0.0]])

    mise_a_jour_douce(principal, cible, 0.005)
    #0,005 × 2 + 0,995 × 0 = 0,01
    assert abs(cible.weight.item() - 0.01) < 1e-6
test("Mise a jour douce", test_mise_a_jour_douce)

#Test 10: les cibles ne recoivent pas de gradient
def test_cibles_gelees():
    agent = TD3()
    for reseau in [agent.acteur_cible, agent.critique1_cible, agent.critique2_cible]:
        for p in reseau.parameters():
            assert p.requires_grad == False
test("Cibles sans gradient", test_cibles_gelees)

#Test 11: bornage de l'action cible (chiffres du PDF)
def test_bornage():
    u_next = torch.tensor([[0.9], [-0.9], [0.0]])
    bruit = torch.tensor([[0.4], [-0.4], [0.4]])

    resultat = ajouter_bruit_borne(u_next, bruit, 0.2)
    #0,9 + 0,2 = 1,1 --> 1.0
    #-0.9 - 0.2 = 0.1
    # 0.0 + 0.2 = 0.2
    attendu = torch.tensor([[1.0], [-1.0], [0.2]])
    assert (resultat - attendu).abs().max() < 1e-6
test("Bornage de l'action cible", test_bornage)
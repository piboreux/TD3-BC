import os
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 1. retour moyen d'une politique aleatoire (graines d'evaluation 100 a 109)
np.random.seed(0)
env = gym.make("Pendulum-v1")
retours = []
for graine in range(100, 110):
    s, info = env.reset(seed=graine)
    retour = 0
    while True:
        u = np.random.uniform(-1, 1)
        a = np.array([2 * u], dtype=np.float32)
        s, r, terminated, truncated, info = env.step(a)
        retour = retour + r
        if terminated or truncated:
            break
    retours.append(retour)
env.close()
hasard = np.mean(retours)
print("retour moyen du hasard :", hasard)

# 2. les courbes de TD3 et de la reference (3 graines chacune)
def lire(dossier):
    courbes = []
    for graine in [0, 1, 2]:
        donnees = np.loadtxt(f"{dossier}/seed_{graine}/evaluations.csv", delimiter=",", skiprows=1)
        courbes.append(donnees)
    pas = courbes[0][:, 0]
    retours = np.array([c[:, 1] for c in courbes])   # [3, 10]
    return pas, retours.mean(axis=0), retours.std(axis=0)

pas, moy_td3, std_td3 = lire("results")
pas, moy_ref, std_ref = lire("results/spinningup_reference")

# 3. le graphique
plt.figure(figsize=(9, 5))
plt.plot(pas, moy_td3, label="mon TD3 (moyenne de 3 graines)", color="tab:blue")
plt.fill_between(pas, moy_td3 - std_td3, moy_td3 + std_td3, color="tab:blue", alpha=0.2)
plt.plot(pas, moy_ref, label="Spinning Up (moyenne de 3 graines)", color="tab:green")
plt.fill_between(pas, moy_ref - std_ref, moy_ref + std_ref, color="tab:green", alpha=0.2)
plt.axhline(hasard, color="tab:red", linestyle="--", label="politique aleatoire")
plt.xlabel("pas d'entrainement")
plt.ylabel("retour moyen (10 episodes, graines 100 a 109)")
plt.title("Pendulum-v1 : hasard, TD3 et reference")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("results/graphiques/hasard_td3_reference.png", dpi=150)
print("graphique sauvegarde : results/graphiques/hasard_td3_reference.png")
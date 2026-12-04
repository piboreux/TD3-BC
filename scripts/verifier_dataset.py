import numpy as np

d = np.load("data/data.npz")
print("contenu :", d.files)

s = d["s"]
u = d["u"]
r = d["r"]
s_next = d["s_next"]
episode_id = d["episode_id"]
mode = d["mode"]
train_ids = d["train_ids"]
val_ids = d["val_ids"]

# 1. les tailles
print("transitions :", len(s))                              # attendu : 50000

# 2. chaque episode a bien 200 pas
nb_pas_par_episode = np.bincount(episode_id)
print("episodes :", len(nb_pas_par_episode))                # attendu : 250
print("pas min et max par episode :", nb_pas_par_episode.min(), nb_pas_par_episode.max())   # 200 200

# 3. les transitions sont bien enchainees dans chaque episode
erreur_max = 0.0
for i in range(len(s) - 1):
    if episode_id[i] == episode_id[i + 1]:
        ecart = np.abs(s_next[i] - s[i + 1]).max()
        if ecart > erreur_max:
            erreur_max = ecart
print("enchainement s_next[i] = s[i+1], ecart max :", erreur_max)   # attendu : 0.0

# 4. partitions disjointes et complete
print("episodes en commun :", len(np.intersect1d(train_ids, val_ids)))        # attendu : 0
print("episodes train + validation :", len(train_ids) + len(val_ids))         # attendu : 250

# 5. les observations sont brutes : cos et sin dans [-1, 1], vitesse dans [-8, 8]
print("cos min/max :", s[:, 0].min(), s[:, 0].max())
print("vitesse min/max :", s[:, 2].min(), s[:, 2].max())

# 6. les graines et les checkpoints enregistres
print("seed_collecte :", d["seed_collecte"])
print("graines reset :", d["graines_reset"][0], "a", d["graines_reset"][-1])
print("bruit :", d["bruit_collecte"])
print("checkpoints :", d["checkpoints"])
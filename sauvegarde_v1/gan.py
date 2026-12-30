"""GAN : apprendre à créer de fausses images satellite.

python gan.py --essai   essai rapide + estimation de la durée
python gan.py           entraînement complet (reprend à la dernière epoch terminée)
"""
import argparse
import csv
import time

import matplotlib
matplotlib.use("Agg")  # enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np

from modeles import keras  # à importer avant torch : choisit PyTorch comme moteur
import torch
from keras import layers

from preparation import CACHE, RESULTATS, SEPARATION, normaliser

EPOCHS = 30
LOT = 64
TAILLE_BRUIT = 100  # le générateur transforme 100 nombres au hasard en une image


def creer_generateur():
    """Le faussaire : bruit -> image 64x64x3."""
    return keras.Sequential([
        keras.Input((TAILLE_BRUIT,)),
        layers.Dense(4 * 4 * 256),
        layers.Reshape((4, 4, 256)),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(128, 4, strides=2, padding="same"),   # 8x8
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(64, 4, strides=2, padding="same"),    # 16x16
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(32, 4, strides=2, padding="same"),    # 32x32
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="sigmoid"),  # 64x64
    ], name="generateur")


def creer_discriminateur():
    """Le policier : image -> un score, élevé si l'image lui paraît vraie."""
    return keras.Sequential([
        keras.Input((64, 64, 3)),
        layers.Conv2D(32, 4, strides=2, padding="same"), layers.LeakyReLU(0.2),   # 32x32
        layers.Conv2D(64, 4, strides=2, padding="same"), layers.LeakyReLU(0.2),   # 16x16
        layers.Conv2D(128, 4, strides=2, padding="same"), layers.LeakyReLU(0.2),  # 8x8
        layers.Conv2D(256, 4, strides=2, padding="same"), layers.LeakyReLU(0.2),  # 4x4
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(1),
    ], name="discriminateur")


def erreur(scores, cible):
    """Entropie croisée entre les scores et la réponse voulue (1 = vraie, 0 = fausse)."""
    return torch.nn.functional.binary_cross_entropy_with_logits(
        scores, torch.full_like(scores, cible))


def tirer_bruit(n, hasard):
    return keras.ops.convert_to_tensor(hasard.normal(size=(n, TAILLE_BRUIT)).astype("float32"))


def entrainer_un_lot(gen, dis, opt_gen, opt_dis, vraies, hasard):
    # 1. Le discriminateur apprend à séparer vraies et fausses images
    #    (0,9 au lieu de 1 : une astuce classique pour qu'il ne soit pas trop sûr de lui)
    fausses = gen(tirer_bruit(len(vraies), hasard), training=True)
    perte_dis = (erreur(dis(vraies, training=True), 0.9)
                 + erreur(dis(fausses.detach(), training=True), 0.0)) / 2
    opt_dis.zero_grad()
    perte_dis.backward()
    opt_dis.step()

    # 2. Le générateur apprend à faire dire « vraie » au discriminateur
    perte_gen = erreur(dis(fausses, training=True), 1.0)
    #    (seuls les poids du générateur changent : inutile de calculer le reste)
    opt_gen.zero_grad()
    perte_gen.backward(inputs=[p for p in gen.parameters() if p.requires_grad])
    opt_gen.step()
    return perte_dis.item(), perte_gen.item()


def generer(gen, bruit):
    with torch.no_grad():
        return keras.ops.convert_to_numpy(gen(bruit, training=False))


def plus_proches(fausses, images, indices):
    """Pour chaque fausse image, la vraie image d'entraînement la plus ressemblante."""
    # Comparaison sur des images réduites en 16x16 : rapide et suffisant
    def reduire(x):
        return x.reshape(len(x), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(x), -1)
    petites = np.concatenate([reduire(normaliser(images[indices[i:i + 512]]))
                              for i in range(0, len(indices), 512)])
    gagnants = [((petites - f) ** 2).sum(1).argmin() for f in reduire(fausses)]
    return normaliser(images[indices[gagnants]])


def dessiner(lignes, titres, chemin):
    """Une grille d'images : une ligne par élément de « lignes »."""
    fig, axes = plt.subplots(len(lignes), len(lignes[0]), squeeze=False,
                             figsize=(1.3 * len(lignes[0]), 1.4 * len(lignes)))
    for rang, titre, ligne in zip(axes, titres, lignes):
        for ax, image in zip(rang, ligne):
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
        rang[0].set_ylabel(titre)
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--essai", action="store_true", help="essai rapide de quelques lots")
    essai = options.parse_args().essai
    dossier = RESULTATS / ("gan_essai" if essai else "gan")
    dossier.mkdir(parents=True, exist_ok=True)
    if essai:  # un essai rapide repart toujours de zéro
        for ancien in dossier.iterdir():
            ancien.unlink()

    # Seulement les images d'entraînement, sans labels, lues sur le disque lot par lot
    with open(SEPARATION, encoding="utf-8") as f:
        indices = np.array([i for i, l in enumerate(csv.DictReader(f)) if l["ensemble"] == "train"])
    images = np.load(CACHE, mmap_mode="r")
    lots_par_epoch = len(indices) // LOT
    epochs, nb_lots = (2, 30) if essai else (EPOCHS, lots_par_epoch)

    keras.utils.set_random_seed(0)
    gen, dis = creer_generateur(), creer_discriminateur()
    opt_gen = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_dis = torch.optim.Adam(dis.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bruit_fixe = tirer_bruit(10, np.random.default_rng(0))  # toujours le même, pour voir les progrès

    # Reprise après une interruption
    sauvegarde, debut_epoch, journal = dossier / "gan.pt", 1, []
    if sauvegarde.exists():
        etat = torch.load(sauvegarde)
        for objet, cle in ((gen, "gen"), (dis, "dis"), (opt_gen, "opt_gen"), (opt_dis, "opt_dis")):
            objet.load_state_dict(etat[cle])
        debut_epoch, journal = etat["epoch"] + 1, etat["journal"]

    for epoch in range(debut_epoch, epochs + 1):
        debut, pertes = time.time(), []
        hasard = np.random.default_rng(epoch)
        ordre = hasard.permutation(indices)
        for i in range(nb_lots):
            choix = np.sort(ordre[i * LOT:(i + 1) * LOT])
            vraies = keras.ops.convert_to_tensor(normaliser(images[choix]))
            pertes.append(entrainer_un_lot(gen, dis, opt_gen, opt_dis, vraies, hasard))
        secondes = time.time() - debut
        perte_dis, perte_gen = np.mean(pertes, axis=0)
        journal.append({"epoch": epoch, "perte_discriminateur": round(float(perte_dis), 4),
                        "perte_generateur": round(float(perte_gen), 4), "secondes": round(secondes)})
        print(f"epoch {epoch} : discriminateur {perte_dis:.3f}, générateur {perte_gen:.3f}, "
              f"{secondes:.0f} s", flush=True)

        np.save(dossier / f"images_{epoch:03d}.npy", generer(gen, bruit_fixe))
        temporaire = dossier / "gan.tmp"  # écrire à côté puis renommer : jamais de fichier coupé
        torch.save({"gen": gen.state_dict(), "dis": dis.state_dict(), "epoch": epoch,
                    "opt_gen": opt_gen.state_dict(), "opt_dis": opt_dis.state_dict(),
                    "journal": journal}, temporaire)
        temporaire.replace(sauvegarde)

    with open(dossier / "pertes.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, journal[0].keys())
        ecrivain.writeheader()
        ecrivain.writerows(journal)

    # Figure 1 : les mêmes 10 bruits au fil de l'entraînement
    etapes = [e for e in (1, 2, 5, 10, 20, 30) if e <= epochs]
    dessiner([np.load(dossier / f"images_{e:03d}.npy") for e in etapes],
             [f"epoch {e}" for e in etapes], dossier / "gan_evolution.png")
    # Figure 2 : le GAN invente-t-il, ou recopie-t-il ses images d'entraînement ?
    fausses = generer(gen, tirer_bruit(10, np.random.default_rng(1)))
    dessiner([fausses, plus_proches(fausses, images, indices)],
             ["créées", "vraies les\nplus proches"], dossier / "gan_images.png")

    if essai:
        total = EPOCHS * lots_par_epoch * journal[-1]["secondes"] / nb_lots
        print(f"Durée totale estimée : {total / 3600:.1f} h pour {EPOCHS} epochs")
    print("Figures enregistrées dans", dossier)


if __name__ == "__main__":
    main()

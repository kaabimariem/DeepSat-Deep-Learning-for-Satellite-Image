"""Version 2 du GAN : images prétraitées, sans quadrillage, entraînement plus stable.

python gan_ameliore.py --essai   essai rapide + estimation de la durée
python gan_ameliore.py           entraînement complet (reprend à la dernière epoch terminée)

Ce qui change par rapport à gan.py (conservé tel quel, avec ses résultats dans resultats/gan/) :
- données : contraste + filtre gaussien (pretraitement.py) ; le discriminateur voit aussi le
  canal Sobel, calculé de la même façon sur les vraies images et sur les images créées ;
- générateur : agrandissement puis convolution, au lieu de Conv2DTranspose (cause du quadrillage) ;
- discriminateur : normalisation spectrale, et comparaison des images du lot entre elles (diversité) ;
- perte hinge au lieu de l'entropie croisée, et discriminateur qui apprend 5 fois plus vite ;
- moyenne glissante des poids du générateur (EMA), utilisée pour créer les images ;
- vraies images retournées et tournées au hasard : vue du ciel, un terrain n'a pas de « haut ».
"""
import argparse
import copy
import csv
import time

from modeles import keras  # noqa: F401  (à importer avant torch)
import numpy as np
import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from gan import TAILLE_BRUIT, dessiner, plus_proches
from preparation import RESULTATS, SEPARATION
from pretraitement import CACHE_PRETRAITE, sobel

EPOCHS = 30
LOT = 64
# Le discriminateur, freiné par la normalisation spectrale, apprend 5 fois plus vite. Réglage courant,
# mais son avantage n'est pas démontré ici : à 5 epochs, des taux égaux donnaient un score proche.
TAUX_GEN, TAUX_DIS = 2e-4, 1e-3
EMA = 0.999
DOSSIER = RESULTATS / "gan_v2"


def creer_generateur():
    """Bruit (100 nombres) -> image 3x64x64 entre 0 et 1."""
    def bloc(entree, sortie):
        return [nn.Upsample(scale_factor=2), nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
                nn.BatchNorm2d(sortie), nn.ReLU()]
    return nn.Sequential(
        nn.Linear(TAILLE_BRUIT, 256 * 4 * 4), nn.Unflatten(1, (256, 4, 4)),
        nn.BatchNorm2d(256), nn.ReLU(),
        *bloc(256, 128), *bloc(128, 64), *bloc(64, 32), *bloc(32, 16),  # 8, 16, 32, 64
        nn.Conv2d(16, 3, 3, padding=1), nn.Sigmoid())


class Discriminateur(nn.Module):
    """Image + contours -> un score, élevé si l'image paraît vraie."""
    def __init__(self):
        super().__init__()
        tailles = [4, 32, 64, 128, 256]
        couches = []
        for entree, sortie in zip(tailles, tailles[1:]):  # 32, 16, 8, 4
            couches += [spectral_norm(nn.Conv2d(entree, sortie, 4, 2, 1)), nn.LeakyReLU(0.2)]
        self.convolutions = nn.Sequential(*couches)
        self.fin = nn.Sequential(spectral_norm(nn.Conv2d(257, 256, 3, padding=1)), nn.LeakyReLU(0.2),
                                 nn.Flatten(), spectral_norm(nn.Linear(256 * 4 * 4, 1)))

    def forward(self, x):
        h = self.convolutions(torch.cat([x, sobel(x)], 1) * 2 - 1)
        # Si toutes les images du lot se ressemblent, cet écart est petit : le générateur est démasqué
        ecart = (h.var(0, unbiased=False) + 1e-8).sqrt().mean().expand(len(h), 1, 4, 4)
        return self.fin(torch.cat([h, ecart], 1))


def tirer_bruit(n, hasard):
    return torch.from_numpy(hasard.normal(size=(n, TAILLE_BRUIT)).astype("float32"))


def tourner(x, hasard):
    """Même rotation et même retournement pour tout le lot, tirés au hasard."""
    x = torch.rot90(x, int(hasard.integers(4)), (2, 3))
    return x.flip(3) if hasard.integers(2) else x


def entrainer_un_lot(gen, dis, moyenne, opt_gen, opt_dis, vraies, hasard):
    # 1. Le discriminateur : score > 1 pour les vraies, < -1 pour les fausses
    fausses = gen(tirer_bruit(len(vraies), hasard))
    s_vraies, s_fausses = dis(vraies), dis(fausses.detach())
    perte_dis = torch.relu(1 - s_vraies).mean() + torch.relu(1 + s_fausses).mean()
    opt_dis.zero_grad()
    perte_dis.backward()
    opt_dis.step()
    # 2. Le générateur : obtenir un score élevé
    dis.requires_grad_(False)
    perte_gen = -dis(fausses).mean()
    opt_gen.zero_grad()
    perte_gen.backward()
    opt_gen.step()
    dis.requires_grad_(True)
    # 3. Moyenne glissante des poids du générateur
    with torch.no_grad():
        for m, p in zip(moyenne.parameters(), gen.parameters()):
            m.lerp_(p, 1 - EMA)
    return perte_dis.item(), perte_gen.item(), s_vraies.mean().item(), s_fausses.mean().item()


def recalculer_normalisation(gen):
    """À faire avant d'utiliser la moyenne des poids : ses statistiques de BatchNorm doivent être
    les siennes. Avec celles du générateur brut, les images sont ternes (distance de Fréchet
    de 620 au lieu de 20 à l'epoch 10). N'utilise que du bruit, aucune image."""
    for couche in gen.modules():
        if isinstance(couche, nn.BatchNorm2d):
            couche.reset_running_stats()
            couche.momentum = None  # moyenne simple sur tous les lots
    gen.train()
    with torch.no_grad():
        for bruit in tirer_bruit(50 * LOT, np.random.default_rng(6)).split(LOT):
            gen(bruit)


def generer(gen, bruit):
    """Images N x 64 x 64 x 3 entre 0 et 1."""
    gen.eval()
    with torch.no_grad():
        return np.concatenate([gen(b).permute(0, 2, 3, 1).numpy() for b in bruit.split(100)])


def charger_generateur(chemin=DOSSIER / "gan.pt"):
    gen = creer_generateur()
    gen.load_state_dict(torch.load(chemin)["moyenne"])
    return gen


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--essai", action="store_true", help="essai rapide de quelques lots")
    essai = options.parse_args().essai
    dossier = RESULTATS / "gan_v2_essai" if essai else DOSSIER
    dossier.mkdir(parents=True, exist_ok=True)
    if essai:  # un essai rapide repart toujours de zéro
        for ancien in dossier.iterdir():
            ancien.unlink()
    if not CACHE_PRETRAITE.exists():
        raise SystemExit("Lancez d'abord : python pretraitement.py")

    # Seulement les images d'entraînement, sans labels
    with open(SEPARATION, encoding="utf-8") as f:
        indices = np.array([i for i, l in enumerate(csv.DictReader(f)) if l["ensemble"] == "train"])
    images = np.load(CACHE_PRETRAITE, mmap_mode="r")
    lots_par_epoch = len(indices) // LOT
    epochs, nb_lots = (2, 30) if essai else (EPOCHS, lots_par_epoch)

    torch.manual_seed(0)
    gen, dis = creer_generateur(), Discriminateur()
    moyenne = copy.deepcopy(gen).requires_grad_(False)
    opt_gen = torch.optim.Adam(gen.parameters(), lr=TAUX_GEN, betas=(0.0, 0.9))
    opt_dis = torch.optim.Adam(dis.parameters(), lr=TAUX_DIS, betas=(0.0, 0.9))
    objets = {"gen": gen, "dis": dis, "moyenne": moyenne, "opt_gen": opt_gen, "opt_dis": opt_dis}
    bruit_fixe = tirer_bruit(10, np.random.default_rng(0))  # le même que dans gan.py

    sauvegarde, debut_epoch, journal = dossier / "gan.pt", 1, []
    if sauvegarde.exists():
        etat = torch.load(sauvegarde)
        for cle, objet in objets.items():
            objet.load_state_dict(etat[cle])
        debut_epoch, journal = etat["epoch"] + 1, etat["journal"]

    for epoch in range(debut_epoch, epochs + 1):
        debut, mesures = time.time(), []
        hasard = np.random.default_rng(epoch)
        ordre = hasard.permutation(indices)
        gen.train()
        for i in range(nb_lots):
            choix = np.sort(ordre[i * LOT:(i + 1) * LOT])
            vraies = torch.from_numpy(images[choix][..., :3]).permute(0, 3, 1, 2).float() / 255
            mesures.append(entrainer_un_lot(gen, dis, moyenne, opt_gen, opt_dis,
                                            tourner(vraies, hasard), hasard))
        secondes = time.time() - debut
        noms = ("perte_discriminateur", "perte_generateur", "score_vraies", "score_fausses")
        ligne = {n: round(float(v), 4) for n, v in zip(noms, np.mean(mesures, axis=0))}
        if not np.isfinite(list(ligne.values())).all():
            raise SystemExit(f"Entraînement instable à l'epoch {epoch} : {ligne}")
        journal.append({"epoch": epoch, **ligne, "secondes": round(secondes)})
        print(journal[-1], flush=True)

        recalculer_normalisation(moyenne)
        np.save(dossier / f"images_{epoch:03d}.npy", generer(moyenne, bruit_fixe))
        temporaire = dossier / "gan.tmp"
        torch.save({**{c: o.state_dict() for c, o in objets.items()},
                    "epoch": epoch, "journal": journal}, temporaire)
        temporaire.replace(sauvegarde)
        if epoch % 5 == 0:  # pour suivre la qualité au fil de l'entraînement
            torch.save({"moyenne": moyenne.state_dict()}, dossier / f"generateur_{epoch:03d}.pt")

    with open(dossier / "pertes.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, journal[0].keys())
        ecrivain.writeheader()
        ecrivain.writerows(journal)

    etapes = [e for e in (1, 5, 10, 20, 30)
              if e <= epochs and (dossier / f"images_{e:03d}.npy").exists()]
    dessiner([np.load(dossier / f"images_{e:03d}.npy") for e in etapes],
             [f"epoch {e}" for e in etapes], dossier / "gan_evolution.png")
    fausses = generer(moyenne, tirer_bruit(10, np.random.default_rng(1)))
    dessiner([fausses, plus_proches(fausses, images[..., :3], indices)],
             ["créées", "vraies les\nplus proches"], dossier / "gan_images.png")
    if essai:
        total = EPOCHS * lots_par_epoch * journal[-1]["secondes"] / nb_lots
        print(f"Durée totale estimée : {total / 3600:.1f} h pour {EPOCHS} epochs")
    print("Figures enregistrées dans", dossier)


if __name__ == "__main__":
    main()

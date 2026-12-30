"""Version 2 : le traitement d'image appliqué AVANT l'entraînement (autoencoder, classifieurs, GAN).

Chaque image passe par : contraste -> filtre gaussien -> Sobel.
Résultat : 64x64x4 = les 3 couleurs traitées + 1 canal de contours.

python pretraitement.py   crée data/images_pretraitees.npy et une figure, puis vérifie le tout

Pas de fuite de données : chaque image est traitée seule, avec des réglages fixes. Aucune
moyenne ni aucun réglage n'est calculé sur l'ensemble des images. Le même calcul sert donc
pour l'entraînement, la validation, le test et predire.py.
"""
from modeles import keras  # noqa: F401  (à importer avant torch : choisit PyTorch comme moteur)
import numpy as np
import torch
import torch.nn.functional as F

from preparation import CACHE, NOMS, RESULTATS, charger

CACHE_PRETRAITE = CACHE.with_name("images_pretraitees.npy")
CANAUX = 4             # rouge, vert, bleu, contours
GAIN_MAX = 2.0         # limite du contraste : sinon une mer unie deviendrait du bruit
SIGMA = 0.6            # flou léger : à 64x64 pixels, un flou plus fort efface les routes
ECHELLE_SOBEL = 2.0    # division fixe, la même pour toutes les images

LUMINOSITE = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def contraste(x):
    """Étire la luminosité vers 0-1 (en ignorant 1 % d'extrêmes). Même gain pour les 3 couleurs."""
    lum = (x * LUMINOSITE).sum(1).flatten(1)
    bas = torch.quantile(lum, 0.01, dim=1).view(-1, 1, 1, 1)
    haut = torch.quantile(lum, 0.99, dim=1).view(-1, 1, 1, 1)
    gain = (1 / (haut - bas).clamp(min=1e-3)).clamp(1.0, GAIN_MAX)
    milieu = (bas + haut) / 2
    # On étire autour du milieu, en le déplaçant juste assez pour rester entre 0 et 1
    demi = gain * (haut - bas) / 2
    centre = torch.minimum(torch.maximum(milieu, demi), 1 - demi)
    return ((x - milieu) * gain + centre).clamp(0, 1)


def gaussien(x):
    """Moyenne pondérée des voisins (filtre 5x5)."""
    d = torch.arange(-2, 3, dtype=x.dtype)
    g = torch.exp(-d ** 2 / (2 * SIGMA ** 2))
    g = g / g.sum()
    noyau = torch.outer(g, g).expand(3, 1, 5, 5)
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), noyau, groups=3)


def sobel(x):
    """Canal de contours entre 0 et 1. Dérivable : le GAN s'en sert aussi sur ses propres images."""
    gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
    noyaux = torch.stack([gx, gx.T]).unsqueeze(1)
    lum = F.pad((x * LUMINOSITE).sum(1, keepdim=True), (1, 1, 1, 1), mode="replicate")
    g = F.conv2d(lum, noyaux)
    return ((g ** 2).sum(1, keepdim=True) + 1e-8).sqrt().div(ECHELLE_SOBEL).clamp(max=1)


def pretraiter(images):
    """Images N x 64 x 64 x 3 en entiers 0-255 -> N x 64 x 64 x 4 en entiers 0-255."""
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (64, 64, 3):
        raise ValueError(f"attendu : N x 64 x 64 x 3 en uint8, reçu {images.shape} {images.dtype}")
    with torch.no_grad():
        x = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float() / 255
        x = gaussien(contraste(x))
        x = torch.cat([x, sobel(x)], 1)
        return (x * 255).round().byte().permute(0, 2, 3, 1).numpy()


def creer_cache():
    """Traite toutes les images une fois pour toutes, par paquets pour économiser la mémoire."""
    brutes = np.load(CACHE, mmap_mode="r")
    temporaire = CACHE_PRETRAITE.with_name("images_pretraitees.tmp.npy")
    sortie = np.lib.format.open_memmap(temporaire, "w+", np.uint8, (len(brutes), 64, 64, CANAUX))
    for i in range(0, len(brutes), 500):
        sortie[i:i + 500] = pretraiter(brutes[i:i + 500])
    sortie.flush()
    del sortie
    temporaire.replace(CACHE_PRETRAITE)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images, etiquettes = charger("val")
    choix = [np.flatnonzero(etiquettes == c)[0] for c in range(10)]
    apres = pretraiter(images[choix])
    fig, axes = plt.subplots(3, 10, figsize=(16, 5.4))
    for c in range(10):
        axes[0, c].imshow(images[choix[c]])
        axes[1, c].imshow(apres[c, :, :, :3])
        axes[2, c].imshow(apres[c, :, :, 3], cmap="gray", vmin=0, vmax=255)
        axes[0, c].set_title(NOMS[c].replace(" ", "\n", 1), fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, nom in zip(axes[:, 0], ("originale", "contraste\n+ gaussien", "Sobel")):
        ax.set_ylabel(nom)
    fig.savefig(RESULTATS / "pretraitement_v2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    if not CACHE_PRETRAITE.exists():
        creer_cache()
    traitees = np.load(CACHE_PRETRAITE, mmap_mode="r")
    print("Images traitées :", traitees.shape, traitees.dtype)
    figure()
    print("Figure enregistrée : resultats/pretraitement_v2.png")


if __name__ == "__main__":
    main()

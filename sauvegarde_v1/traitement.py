"""Traitement d'image : contraste, réduction du bruit et détection des contours.

python traitement.py   crée resultats/traitement_images.png
"""
import matplotlib
matplotlib.use("Agg")  # enregistre la figure sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from preparation import NOMS, RESULTATS, charger

EXEMPLES = [1, 3, 7, 8]  # forêt, autoroute, zone résidentielle, rivière


def ameliorer_contraste(image):
    """Étire les couleurs pour utiliser toute la plage 0-255 (en ignorant 1 % d'extrêmes)."""
    return ImageOps.autocontrast(image, cutoff=1)


def ajouter_bruit(image, hasard, force=20):
    """Simule un capteur de mauvaise qualité : on ajoute un petit nombre aléatoire à chaque pixel."""
    bruit = hasard.normal(0, force, (*image.size[::-1], 3))
    return Image.fromarray(np.clip(np.asarray(image) + bruit, 0, 255).astype("uint8"))


def reduire_bruit(image):
    """Filtre gaussien : chaque pixel devient une moyenne pondérée de ses voisins."""
    return image.filter(ImageFilter.GaussianBlur(1))


def detecter_contours(image):
    """Filtre de Sobel : clair là où la luminosité change vite (routes, bords de champs)."""
    gris = np.pad(np.asarray(image.convert("L"), dtype=float), 1, mode="edge")
    gx = (gris[:-2, 2:] + 2 * gris[1:-1, 2:] + gris[2:, 2:]
          - gris[:-2, :-2] - 2 * gris[1:-1, :-2] - gris[2:, :-2])
    gy = (gris[2:, :-2] + 2 * gris[2:, 1:-1] + gris[2:, 2:]
          - gris[:-2, :-2] - 2 * gris[:-2, 1:-1] - gris[:-2, 2:])
    force = np.hypot(gx, gy)
    return Image.fromarray((255 * force / max(force.max(), 1)).astype("uint8"))


def erreur(a, b):
    """Écart moyen entre deux images, en niveaux de couleur (0 à 255)."""
    return np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).mean()


def main():
    images, etiquettes = charger("val")
    hasard = np.random.default_rng(0)

    # Le filtre réduit-il vraiment le bruit ? On le mesure sur 500 images au hasard
    avant, apres = [], []
    for i in hasard.choice(len(images), 500, replace=False):
        originale = Image.fromarray(images[i])
        bruitee = ajouter_bruit(originale, hasard)
        avant.append(erreur(originale, bruitee))
        apres.append(erreur(originale, reduire_bruit(bruitee)))
    print(f"Écart avec l'original : {np.mean(avant):.1f} avec bruit, "
          f"{np.mean(apres):.1f} après le filtre (sur 255)")

    titres = ["originale", "contraste amélioré", "bruit ajouté", "bruit réduit", "contours (Sobel)"]
    fig, axes = plt.subplots(len(EXEMPLES), 5, figsize=(11, 9))
    for ligne, classe in zip(axes, EXEMPLES):
        image = Image.fromarray(images[etiquettes == classe][0])
        bruitee = ajouter_bruit(image, hasard)
        etapes = [image, ameliorer_contraste(image), bruitee, reduire_bruit(bruitee),
                  detecter_contours(image)]
        for ax, etape in zip(ligne, etapes):
            ax.imshow(etape, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        ligne[0].set_ylabel(NOMS[classe])
    for ax, titre in zip(axes[0], titres):
        ax.set_title(titre, fontsize=11)
    fig.savefig(RESULTATS / "traitement_images.png", dpi=150, bbox_inches="tight")
    print("Figure enregistrée : resultats/traitement_images.png")


if __name__ == "__main__":
    main()

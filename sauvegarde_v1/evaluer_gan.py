"""Mesure la qualité et la diversité des images du GAN, comparées à de vraies images.

python evaluer_gan.py   (après gan.py)   crée resultats/gan/mesures.json
"""
import json

import numpy as np

from evaluation import charger_classifieur, meilleur_modele
from gan import creer_generateur, generer, tirer_bruit, torch
from preparation import NOMS, RESULTATS, charger, normaliser

NOMBRE = 1000


def reduire(x):
    """Images en 16x16, aplaties : suffisant pour comparer leur contenu général."""
    return x.reshape(len(x), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(x), -1)


def distances(a, b):
    """Écart quadratique moyen entre chaque image de a et chaque image de b."""
    carres = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(carres, 0) / a.shape[1])


def mesurer(images, entrainement, classifieur):
    petites = reduire(images)
    paires = distances(petites, petites)[np.triu_indices(len(images), 1)]
    classes = classifieur.predict(images, batch_size=256, verbose=0).argmax(1)
    return {
        # Diversité : deux images prises au hasard sont-elles différentes ?
        "ecart_entre_images": float(paires.mean()),
        # Netteté : différence moyenne entre deux pixels voisins
        "nettete": float(np.abs(np.diff(images, axis=1)).mean() + np.abs(np.diff(images, axis=2)).mean()) / 2,
        # Copie : distance à l'image d'entraînement la plus proche (0 = copie)
        "distance_entrainement": float(np.median(distances(petites, entrainement).min(1))),
        # Terrains reconnus par le classifieur final, en %
        "terrains": {n: round(100 * float((classes == c).mean()), 1) for c, n in enumerate(NOMS)},
    }


def main():
    gen = creer_generateur()
    gen.load_state_dict(torch.load(RESULTATS / "gan" / "gan.pt")["gen"])
    fausses = generer(gen, tirer_bruit(NOMBRE, np.random.default_rng(2)))

    train = charger("train")[0]
    entrainement = np.concatenate([reduire(normaliser(train[i:i + 1000]))
                                   for i in range(0, len(train), 1000)])
    # Référence : de vraies images de validation, jamais vues par le GAN
    val = charger("val")[0]
    vraies = normaliser(val[np.random.default_rng(2).choice(len(val), NOMBRE, replace=False)])

    classifieur = charger_classifieur(meilleur_modele())
    mesures = {"creees": mesurer(fausses, entrainement, classifieur),
               "vraies": mesurer(vraies, entrainement, classifieur)}
    (RESULTATS / "gan" / "mesures.json").write_text(
        json.dumps(mesures, indent=1, ensure_ascii=False), encoding="utf-8")
    for nom in ("ecart_entre_images", "nettete", "distance_entrainement"):
        print(f"{nom:22s} créées {mesures['creees'][nom]:.4f}   vraies {mesures['vraies'][nom]:.4f}")
    for terrain in NOMS:
        print(f"{terrain:22s} créées {mesures['creees']['terrains'][terrain]:5.1f} %   "
              f"vraies {mesures['vraies']['terrains'][terrain]:5.1f} %")


if __name__ == "__main__":
    main()

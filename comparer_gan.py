"""Compare le GAN d'origine et le GAN amélioré, avec les mêmes mesures.

python comparer_gan.py   crée resultats/gan_v2/comparaison.json et comparaison.png

Les deux GAN n'ont pas appris les mêmes images (originales / traitées). Pour rester juste, on
compare dans le même domaine : les images de l'ancien GAN reçoivent le traitement de la version 2.
Le score de l'ancien GAN face aux images originales, son propre domaine, est aussi donné.
Référence : les images de TEST, jamais vues par aucun GAN.

- distance de Fréchet (plus petit = mieux) : écart entre vraies et fausses images, vues par
  l'encoder du classifieur final de la version 1. Même formule que le FID, mais avec un autre
  réseau : les valeurs ne sont PAS comparables aux FID publiés.
- écart de spectre (plus petit = mieux) : repère les textures artificielles comme le quadrillage.
"""
import json

from evaluation import DOSSIER_V2, charger_classifieur, meilleur_modele
import numpy as np
import torch

import gan
import gan_ameliore
from evaluer_gan import distances, reduire
from preparation import NOMS, RESULTATS, charger, normaliser
from pretraitement import pretraiter, sobel

NOMBRE = 4000


def frechet(a, b):
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    valeurs = np.linalg.eigvals(ca @ cb).real.clip(min=0)
    return float(((ma - mb) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(valeurs).sum())


def spectre(images):
    gris = images.mean(-1)
    gris = gris - gris.mean((1, 2), keepdims=True)
    return np.log10((np.abs(np.fft.fft2(gris)) ** 2).mean(0) + 1e-8)


def mesurer(images, vraies, entrainement, modele):
    encoder, tete = modele.layers
    codes, codes_vrais = (encoder.predict(x, batch_size=256, verbose=0) for x in (images, vraies))
    classes = tete(codes).detach().numpy().argmax(1)
    petites = reduire(images[:1000])
    return {
        "frechet": frechet(codes.astype("float64"), codes_vrais.astype("float64")),
        "ecart_spectre": float(np.abs(spectre(images) - spectre(vraies)).mean()),
        "diversite": float(distances(petites, petites)[np.triu_indices(1000, 1)].mean()),
        "distance_entrainement": float(np.median(distances(petites, entrainement).min(1))),
        "terrains": {n: round(100 * float((classes == c).mean()), 1) for c, n in enumerate(NOMS)},
    }


def traiter(images):
    """Le traitement de la version 2, sans le canal Sobel. Images entre 0 et 1."""
    entiers = (images * 255).round().astype("uint8")
    return np.concatenate([normaliser(pretraiter(entiers[i:i + 500])[..., :3])
                           for i in range(0, len(entiers), 500)])


def codes_v2(encoder, images):
    """Codes du classifieur de la version 2, qui attend les couleurs traitées et le canal Sobel."""
    codes = []
    for i in range(0, len(images), 500):
        x = torch.from_numpy(images[i:i + 500].copy()).permute(0, 3, 1, 2)
        with torch.no_grad():
            x = torch.cat([x, sobel(x)], 1).permute(0, 2, 3, 1).numpy()
        codes.append(encoder.predict(x, batch_size=250, verbose=0))
    return np.concatenate(codes).astype("float64")


def petits(images, traitement):
    paquets = (normaliser(images[i:i + 1000]) for i in range(0, len(images), 1000))
    return np.concatenate([reduire(traiter(p) if traitement else p) for p in paquets])


def main():
    ancien = gan.creer_generateur()
    ancien.load_state_dict(torch.load(RESULTATS / "gan" / "gan.pt")["gen"])
    bruit = gan_ameliore.tirer_bruit(NOMBRE, np.random.default_rng(3))
    v1 = np.concatenate([gan.generer(ancien, b) for b in bruit.split(100)])
    v2 = gan_ameliore.generer(gan_ameliore.charger_generateur(), bruit)

    modele = charger_classifieur(meilleur_modele())
    ordre = np.random.default_rng(3)
    test, train = normaliser(charger("test")[0]), charger("train")[0]
    temoin = normaliser(train[np.sort(ordre.choice(len(train), NOMBRE, replace=False))])
    test_t, train_t = traiter(test), petits(train, True)
    resultats = {
        "domaine_traite": {
            "ancien_gan": mesurer(traiter(v1), test_t, train_t, modele),
            "nouveau_gan": mesurer(v2, test_t, train_t, modele),
            # Le meilleur score possible : de vraies images d'entraînement
            "vraies_images": mesurer(traiter(temoin), test_t, train_t, modele)},
        "domaine_original": {
            "ancien_gan": mesurer(v1, test, petits(train, False), modele),
            "vraies_images": mesurer(temoin, test, petits(train, False), modele)},
    }
    # Une vraie image d'entraînement est à distance 0 d'elle-même : on prend le test à la place
    for nom, t in (("domaine_traite", test_t), ("domaine_original", test)):
        entrainement = train_t if nom == "domaine_traite" else petits(train, False)
        resultats[nom]["vraies_images"]["distance_entrainement"] = float(
            np.median(distances(reduire(t[:: len(t) // 1000][:1000]), entrainement).min(1)))
    # Deuxième avis : le classifieur de la version 2, entraîné sur des images traitées
    if list(DOSSIER_V2.glob("[ABC]_*.json")):
        encoder = charger_classifieur(meilleur_modele(DOSSIER_V2), DOSSIER_V2, canaux=4).layers[0]
        codes_test = codes_v2(encoder, test_t)
        for nom, x in (("ancien_gan", traiter(v1)), ("nouveau_gan", v2), ("vraies_images", traiter(temoin))):
            resultats["domaine_traite"][nom]["frechet_classifieur_v2"] = frechet(codes_v2(encoder, x), codes_test)
    (gan_ameliore.DOSSIER / "comparaison.json").write_text(
        json.dumps(resultats, indent=1, ensure_ascii=False), encoding="utf-8")
    for domaine, lignes in resultats.items():
        print(domaine)
        for nom, m in lignes.items():
            print(f"  {nom:14s}", {k: round(v, 4) for k, v in m.items() if k != "terrains"})

    hasard = np.random.default_rng(4).choice(len(test), 12, replace=False)
    gan.dessiner([v1[:12], traiter(v1[:12]), v2[:12], test_t[hasard]],
                 ["ancien", "ancien,\ntraité", "nouveau", "vraies,\ntraitées"],
                 gan_ameliore.DOSSIER / "comparaison.png")


if __name__ == "__main__":
    main()

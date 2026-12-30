"""Vérifications de la version 2.   python tests_v2.py"""
import csv
import json

from modeles import creer_autoencoder, creer_classifieur
import numpy as np
import torch

import gan_ameliore
from evaluation import charger_classifieur
from preparation import CACHE, RESULTATS, SEPARATION, charger, normaliser
from pretraitement import CACHE_PRETRAITE, pretraiter, sobel

brutes, traitees = np.load(CACHE, mmap_mode="r"), np.load(CACHE_PRETRAITE, mmap_mode="r")
with open(SEPARATION, encoding="utf-8") as f:
    lignes = list(csv.DictReader(f))
hasard = np.random.default_rng(0)


def test_dimensions_et_normalisation():
    assert traitees.shape == (27000, 64, 64, 4) and traitees.dtype == np.uint8
    x = normaliser(traitees[:2000])
    assert x.dtype == np.float32 and x.min() >= 0 and x.max() <= 1 and np.isfinite(x).all()
    for mauvaise in (np.zeros((1, 32, 32, 3), np.uint8), np.zeros((1, 64, 64, 3), np.float32)):
        try:
            pretraiter(mauvaise)
        except ValueError:
            continue
        raise AssertionError("une entrée incorrecte a été acceptée")


def test_meme_traitement_partout():
    """Le cache de chaque ensemble est exactement ce que donne pretraiter() sur l'image brute."""
    for ensemble in ("train", "val", "test"):
        indices = np.array([i for i, l in enumerate(lignes) if l["ensemble"] == ensemble])
        choix = np.sort(hasard.choice(indices, 300, replace=False))
        assert (pretraiter(brutes[choix]) == traitees[choix]).all(), ensemble


def test_pas_de_fuite():
    """Une image donne le même résultat seule ou avec d'autres ; les ensembles sont disjoints."""
    lot = brutes[:20]
    seules = np.concatenate([pretraiter(lot[i:i + 1]) for i in range(20)])
    assert (seules == pretraiter(lot)).all()
    noms = {e: {l["image"] for l in lignes if l["ensemble"] == e} for e in ("train", "val", "test")}
    assert [len(noms[e]) for e in ("train", "val", "test")] == [18900, 4050, 4050]
    assert not (noms["train"] & noms["val"] or noms["train"] & noms["test"] or noms["val"] & noms["test"])


def test_copies_apres_traitement():
    """Le traitement ne doit pas rendre identiques des images de train et de test."""
    vues = {}
    for i, l in enumerate(lignes):
        vues.setdefault(traitees[i].tobytes().__hash__(), set()).add(l["ensemble"])
    assert not [v for v in vues.values() if len(v) > 1]


def test_reseaux():
    for canaux in (3, 4):
        x = np.zeros((2, 64, 64, canaux), "float32")
        ae, enc = creer_autoencoder(canaux)
        assert ae.predict(x, verbose=0).shape == x.shape
        assert creer_classifieur("A", enc.get_weights(), canaux).predict(x, verbose=0).shape == (2, 10)


def test_gan():
    gen, dis = gan_ameliore.creer_generateur(), gan_ameliore.Discriminateur()
    image = gen(torch.randn(8, 100))
    assert image.shape == (8, 3, 64, 64) and 0 <= image.min() and image.max() <= 1
    assert dis(image).shape == (8, 1)
    dis(image).sum().backward()  # le gradient doit traverser le filtre de Sobel
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gen.parameters())
    unie = torch.full((2, 3, 64, 64), 0.3, requires_grad=True)
    sobel(unie).sum().backward()
    assert torch.isfinite(unie.grad).all()


def test_normalisation_de_la_moyenne():
    """Les images doivent être presque les mêmes en mode création et en mode entraînement."""
    gen = gan_ameliore.creer_generateur()
    for couche in gen.modules():
        if isinstance(couche, torch.nn.BatchNorm2d):
            couche.running_var.fill_(50)  # statistiques volontairement fausses
    bruit = gan_ameliore.tirer_bruit(256, np.random.default_rng(1))
    reference = gen.train()(bruit).detach().permute(0, 2, 3, 1).numpy()
    for couche in gen.modules():
        if isinstance(couche, torch.nn.BatchNorm2d):
            couche.running_var.fill_(50)
    avant = np.abs(gan_ameliore.generer(gen, bruit) - reference).mean()
    gan_ameliore.recalculer_normalisation(gen)
    apres = np.abs(gan_ameliore.generer(gen, bruit) - reference).mean()
    assert apres < avant / 5, (avant, apres)


def test_version_1_intacte():
    """Les anciens modèles donnent toujours les scores enregistrés."""
    x, y = charger("test")
    with open(RESULTATS / "scores_detailles.csv", encoding="utf-8") as f:
        scores = {(l["modele"], l["pourcentage"], l["graine"]): float(l["accuracy"]) for l in csv.DictReader(f)}
    for nom, cle in (("B_100_g2", ("B", "100", "2")), ("A_001_g0", ("A", "1", "0"))):
        pred = charger_classifieur(nom).predict(normaliser(x), batch_size=256, verbose=0).argmax(1)
        assert round(float((pred == y).mean()), 4) == scores[cle], nom


if __name__ == "__main__":
    echecs = 0
    for nom, fonction in list(globals().items()):
        if nom.startswith("test_"):
            try:
                fonction()
                print("OK    ", nom, flush=True)
            except Exception as erreur:
                echecs += 1
                print("ECHEC ", nom, repr(erreur), flush=True)
    raise SystemExit(echecs)

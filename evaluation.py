"""Étape 4 : mesurer les modèles sur le test et créer les tableaux et les figures.

python evaluation.py                   version 1, dans resultats/
python evaluation.py --pretraitement   version 2 (images traitées), dans resultats/evaluation_v2/
"""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")  # enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from entrainement import GRAINES, POURCENTAGES
from modeles import creer_autoencoder, creer_classifieur
from preparation import CACHE, NOMS, RESULTATS, charger, normaliser
from pretraitement import CACHE_PRETRAITE

DOSSIER = RESULTATS / "modeles"
DOSSIER_V2 = RESULTATS / "modeles_v2"
LEGENDES = {"A": "A : pré-entraîné puis ajusté", "B": "B : sans pré-entraînement",
            "C": "C : pré-entraîné et gelé"}
COULEURS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}


def charger_classifieur(nom, dossier=DOSSIER, canaux=3):
    """Recrée le réseau et charge ses poids (la structure est la même pour A, B et C)."""
    modele = creer_classifieur("B", canaux=canaux)
    modele.load_weights(dossier / f"{nom}.weights.h5")
    return modele


def meilleur_modele(dossier=DOSSIER):
    """Le modèle utilisé par predire.py : choisi sur la VALIDATION, jamais sur le test."""
    essais = [f for f in dossier.glob("[ABC]_*.json")]
    return max(essais, key=lambda f: json.loads(f.read_text(encoding="utf-8"))["val_accuracy"]).stem


def ecrire_csv(chemin, lignes):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, lignes[0].keys())
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


def figure_principale(scores, sortie):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(POURCENTAGES))
    for modele, legende in LEGENDES.items():
        valeurs = 100 * np.array([scores[modele, p] for p in POURCENTAGES])[:, :, 0]
        ax.errorbar(x, valeurs.mean(1), yerr=valeurs.std(1, ddof=1), label=legende,
                    color=COULEURS[modele], marker="o", markersize=7, linewidth=2, capsize=4)
    ax.set_xticks(x, [f"{p} %" for p in POURCENTAGES])
    ax.set_xlabel("Part des labels d'entraînement utilisée")
    ax.set_ylabel("Accuracy sur le test (%)")
    ax.set_title("Accuracy selon la quantité de labels\n"
                 f"(moyenne et écart-type sur {len(GRAINES)} graines)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(sortie / "accuracy_selon_labels.png", dpi=150, bbox_inches="tight")


def figure_confusion(matrice, nom, sortie):
    pourcents = 100 * matrice / matrice.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(pourcents, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if matrice[i, j]:
                ax.text(j, i, f"{pourcents[i, j]:.0f}", ha="center", va="center",
                        color="white" if pourcents[i, j] > 55 else "#191919")
    ax.set_xticks(range(10), NOMS, rotation=40, ha="right")
    ax.set_yticks(range(10), NOMS)
    ax.set_xlabel("Terrain prédit")
    ax.set_ylabel("Vrai terrain")
    ax.set_title(f"Matrice de confusion sur le test, modèle {nom}\n(% des images de chaque ligne)")
    fig.savefig(sortie / "matrice_confusion.png", dpi=150, bbox_inches="tight")


def figure_reconstructions(x_test, y_test, dossier, sortie):
    """Une image de test par classe : en haut l'original, en bas la reconstruction."""
    autoencoder, _ = creer_autoencoder(x_test.shape[-1])
    autoencoder.load_weights(dossier / "autoencoder_g0.weights.h5")
    images = np.stack([x_test[y_test == c][0] for c in range(10)])
    copies = autoencoder.predict(images, verbose=0)
    fig, axes = plt.subplots(2, 10, figsize=(16, 4))
    for c in range(10):
        axes[0, c].imshow(images[c, :, :, :3])
        axes[1, c].imshow(copies[c, :, :, :3])
        axes[0, c].set_title(NOMS[c].replace(" ", "\n", 1), fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("original")
    axes[1, 0].set_ylabel("reconstruit")
    fig.savefig(sortie / "reconstructions.png", dpi=150, bbox_inches="tight")


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--pretraitement", action="store_true", help="version 2 : images traitées")
    v2 = options.parse_args().pretraitement
    dossier, cache, canaux = (DOSSIER_V2, CACHE_PRETRAITE, 4) if v2 else (DOSSIER, CACHE, 3)
    sortie = RESULTATS / "evaluation_v2" if v2 else RESULTATS
    sortie.mkdir(exist_ok=True)
    x_test, y_test = charger("test", cache)
    x_test = normaliser(x_test)
    choisi = meilleur_modele(dossier)

    # 1. Mesurer chaque modèle entraîné
    details, scores = [], {}
    for modele in LEGENDES:
        for p in POURCENTAGES:
            for g in GRAINES:
                nom = f"{modele}_{p:03d}_g{g}"
                pred = charger_classifieur(nom, dossier, canaux).predict(x_test, batch_size=256, verbose=0).argmax(1)
                acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
                scores.setdefault((modele, p), []).append((acc, f1))
                details.append({"modele": modele, "pourcentage": p, "graine": g,
                                "accuracy": round(acc, 4), "f1_macro": round(f1, 4)})
                if nom == choisi:
                    matrice = confusion_matrix(y_test, pred)
    ecrire_csv(sortie / "scores_detailles.csv", details)

    # 2. Moyenne et écart-type sur les graines
    resume = []
    for (modele, p), s in scores.items():
        moyenne, ecart = 100 * np.mean(s, axis=0), 100 * np.std(s, axis=0, ddof=1)
        resume.append({"modele": modele, "pourcentage": p,
                       "accuracy_moyenne": round(moyenne[0], 1), "accuracy_ecart": round(ecart[0], 1),
                       "f1_moyen": round(moyenne[1], 1), "f1_ecart": round(ecart[1], 1)})
        print(f"{modele} {p:3d} % : accuracy {moyenne[0]:.1f} ± {ecart[0]:.1f}, "
              f"F1 macro {moyenne[1]:.1f} ± {ecart[1]:.1f}")
    ecrire_csv(sortie / "scores_resume.csv", resume)

    # 3. Le pré-entraînement aide-t-il ? Écart A - B, graine par graine
    print("\nGain du pré-entraînement (accuracy de A moins B, en points) :")
    for p in POURCENTAGES:
        gains = [100 * (a[0] - b[0]) for a, b in zip(scores["A", p], scores["B", p])]
        print(f"  {p:3d} % : " + ", ".join(f"{g:+.1f}" for g in gains) + f"  moyenne {np.mean(gains):+.1f}")

    # 4. Confusions du modèle final
    print(f"\nModèle final (choisi sur la validation) : {choisi}")
    erreurs = matrice.copy()
    np.fill_diagonal(erreurs, 0)
    for k in erreurs.ravel().argsort()[::-1][:5]:
        vrai, predit = divmod(k, 10)
        print(f"  {NOMS[vrai]} pris pour {NOMS[predit]} : {erreurs[vrai, predit]} images "
              f"sur {matrice[vrai].sum()}")

    figure_principale(scores, sortie)
    figure_confusion(matrice, choisi, sortie)
    figure_reconstructions(x_test, y_test, dossier, sortie)
    print("\nTableaux et figures enregistrés dans", sortie)


if __name__ == "__main__":
    main()

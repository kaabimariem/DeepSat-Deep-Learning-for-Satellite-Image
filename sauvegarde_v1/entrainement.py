"""Étape 3 : pré-entraîner les autoencoders puis entraîner les modèles A, B et C.

python entrainement.py --essai   essai rapide + estimation de la durée totale
python entrainement.py           entraînement complet (reprend là où il s'est arrêté)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import torch

from modeles import creer_autoencoder, creer_classifieur, keras
from preparation import RESULTATS, charger, normaliser

GRAINES = [0, 1, 2]
POURCENTAGES = [1, 5, 10, 100]
LOT = 64

# Autoencoder
EPOCHS_AE, PATIENCE_AE = 20, 4
# Classifieurs : même budget pour tous, compté en mises à jour des poids.
# Un "tour" = 100 mises à jour, puis une mesure sur la validation.
MAJ_PAR_TOUR, TOURS, PATIENCE = 100, 40, 8

# Sur CPU, deux entraînements en parallèle (2 threads chacun) vont plus vite qu'un seul
GPU = torch.cuda.is_available()
PROCESSUS = 1 if GPU else 2


@lru_cache
def donnees():
    """Charge une seule fois les données. Le test n'est jamais chargé dans ce fichier."""
    if not GPU:
        torch.set_num_threads(2)
    return charger("train"), charger("val")


def lots(images, etiquettes, graine):
    """Donne sans fin des lots mélangés. Sans étiquettes, la cible est l'image elle-même."""
    hasard = np.random.default_rng(graine)
    while True:
        ordre = hasard.permutation(len(images))
        for debut in range(0, len(ordre), LOT):
            choix = ordre[debut:debut + LOT]
            x = images[choix]
            if x.dtype == np.uint8:  # images brutes (les codes du modèle C sont déjà prêts)
                x = normaliser(x)
            yield x, (x if etiquettes is None else etiquettes[choix])


def choisir_labels(etiquettes, pourcentage, graine):
    """Tire le même nombre d'images par classe. Ne dépend pas du modèle : A, B et C ont les mêmes."""
    if pourcentage == 100:
        return np.arange(len(etiquettes))
    par_classe = round(len(etiquettes) * pourcentage / 100 / 10)
    hasard = np.random.default_rng(graine)
    return np.concatenate([hasard.permutation(np.flatnonzero(etiquettes == c))[:par_classe]
                           for c in range(10)])


def arret(mesure, mode, patience):
    """Early stopping : on s'arrête sans progrès et on garde les meilleurs poids."""
    return keras.callbacks.EarlyStopping(monitor=mesure, mode=mode, patience=patience,
                                         restore_best_weights=True)


def enregistrer(modele, chemin, infos):
    """Les poids d'abord, le .json à la fin : si le .json existe, l'essai est terminé."""
    modele.save_weights(chemin.with_suffix(".weights.h5"))
    chemin.with_suffix(".json").write_text(json.dumps(infos, indent=1), encoding="utf-8")


def entrainer_autoencoder(graine, dossier, epochs):
    chemin = dossier / f"autoencoder_g{graine}"
    if chemin.with_suffix(".json").exists():
        return
    train, val = donnees()
    debut = time.time()
    keras.utils.set_random_seed(graine)
    autoencoder, _ = creer_autoencoder()
    x_val = normaliser(val[0])
    h = autoencoder.fit(lots(train[0], None, graine), epochs=epochs,
                        steps_per_epoch=int(np.ceil(len(train[0]) / LOT)),
                        validation_data=(x_val, x_val), validation_batch_size=256,
                        callbacks=[arret("val_loss", "min", PATIENCE_AE)], shuffle=False, verbose=0)
    infos = {"graine": graine, "epochs": len(h.history["loss"]),
             "val_mse": min(h.history["val_loss"]), "secondes": time.time() - debut,
             "historique": h.history}
    enregistrer(autoencoder, chemin, infos)
    print(f"autoencoder g{graine} : {infos['epochs']} epochs, "
          f"MSE val {infos['val_mse']:.5f}, {infos['secondes']:.0f} s", flush=True)


def entrainer_classifieur(modele, pourcentage, graine, dossier, tours):
    chemin = dossier / f"{modele}_{pourcentage:03d}_g{graine}"
    if chemin.with_suffix(".json").exists():
        return
    train, val = donnees()
    debut = time.time()
    choix = choisir_labels(train[1], pourcentage, graine)
    x_train, x_val = train[0][choix], normaliser(val[0])

    autoencoder, encoder_ae = creer_autoencoder()
    autoencoder.load_weights(dossier / f"autoencoder_g{graine}.weights.h5")
    keras.utils.set_random_seed(graine)  # même tête de départ pour A, B et C
    classifieur = creer_classifieur(modele, encoder_ae.get_weights())
    reseau = classifieur
    if modele == "C":
        # L'encoder est gelé : ses codes ne changent jamais. On les calcule une seule fois
        # et on entraîne la tête dessus. Le résultat est le même, en beaucoup plus rapide.
        encoder, tete = classifieur.layers
        x_train = encoder.predict(normaliser(x_train), batch_size=256, verbose=0)
        x_val = encoder.predict(x_val, batch_size=256, verbose=0)
        reseau = keras.Sequential([keras.Input(x_train.shape[1:]), tete])
        reseau.compile(optimizer=keras.optimizers.Adam(1e-3),
                       loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    h = reseau.fit(lots(x_train, train[1][choix], graine), epochs=tours,
                   steps_per_epoch=MAJ_PAR_TOUR,
                   validation_data=(x_val, val[1]), validation_batch_size=256,
                   callbacks=[arret("val_accuracy", "max", PATIENCE)], shuffle=False, verbose=0)
    infos = {"modele": modele, "pourcentage": pourcentage, "graine": graine,
             "nb_labels": len(choix), "tours": len(h.history["loss"]),
             "val_accuracy": max(h.history["val_accuracy"]), "secondes": time.time() - debut,
             "historique": h.history}
    enregistrer(classifieur, chemin, infos)
    print(f"{chemin.name} : {infos['tours']} tours, accuracy val {infos['val_accuracy']:.3f}, "
          f"{infos['secondes']:.0f} s", flush=True)


def lancer(fonction, taches):
    """Exécute les tâches, PROCESSUS à la fois."""
    with ProcessPoolExecutor(PROCESSUS) as equipe:
        for resultat in [equipe.submit(fonction, *t) for t in taches]:
            resultat.result()  # affiche l'erreur s'il y en a une


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--essai", action="store_true", help="essai rapide d'une epoch")
    essai = options.parse_args().essai
    dossier = RESULTATS / ("essai_rapide" if essai else "modeles")
    dossier.mkdir(parents=True, exist_ok=True)
    if essai:  # un essai rapide repart toujours de zéro
        for ancien in dossier.glob("*_g*"):
            ancien.unlink()
    graines = GRAINES[:PROCESSUS] if essai else GRAINES
    pourcentages = [100] if essai else POURCENTAGES
    epochs, tours = (1, 1) if essai else (EPOCHS_AE, TOURS)

    # D'abord les autoencoders (sans labels), ensuite les classifieurs
    lancer(entrainer_autoencoder, [(g, dossier, epochs) for g in graines])
    lancer(entrainer_classifieur, [(m, p, g, dossier, tours) for g in graines
                                   for p in pourcentages for m in "ABC"])

    if essai:
        temps = {f.stem: json.loads(f.read_text(encoding="utf-8"))["secondes"]
                 for f in dossier.glob("*.json")}
        moyenne = {k: np.mean([s for nom, s in temps.items() if nom.startswith(k)])
                   for k in ("auto", "A", "B", "C")}
        total = len(GRAINES) / PROCESSUS * (
            moyenne["auto"] * EPOCHS_AE + len(POURCENTAGES) * TOURS *
            (moyenne["A"] + moyenne["B"]) + len(POURCENTAGES) * moyenne["C"])
        print(f"Durée totale estimée : {total / 3600:.1f} h au maximum "
              "(moins si l'early stopping arrête avant)")


if __name__ == "__main__":
    main()

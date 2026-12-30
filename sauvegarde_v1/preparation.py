"""Étape 1 : trouver les images, les vérifier et créer la séparation 70/15/15."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).parent
RESULTATS = RACINE / "resultats"
SEPARATION = RESULTATS / "separation.csv"      # quelle image va dans quel ensemble
CACHE = RACINE / "data" / "images.npy"         # toutes les images dans un seul fichier

# Nom du dossier -> nom affiché en français
CLASSES = {
    "AnnualCrop": "culture annuelle",
    "Forest": "forêt",
    "HerbaceousVegetation": "végétation herbacée",
    "Highway": "autoroute",
    "Industrial": "zone industrielle",
    "Pasture": "pâturage",
    "PermanentCrop": "culture permanente",
    "Residential": "zone résidentielle",
    "River": "rivière",
    "SeaLake": "mer ou lac",
}
NOMS = list(CLASSES.values())


def trouver_dossier():
    """Cherche le dossier qui contient les 10 classes (dans data/ ou ailleurs dans le projet)."""
    for base in (RACINE / "data", RACINE):
        for dossier in sorted(base.rglob("AnnualCrop")):
            if all((dossier.parent / c).is_dir() for c in CLASSES):
                return dossier.parent
    raise SystemExit("Dossiers des classes introuvables : placez EuroSAT RGB dans data/")


def charger(ensemble):
    """Renvoie (images en entiers 0-255, étiquettes) pour 'train', 'val' ou 'test'."""
    with open(SEPARATION, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    indices = [i for i, l in enumerate(lignes) if l["ensemble"] == ensemble]
    etiquettes = np.array([int(lignes[i]["etiquette"]) for i in indices])
    return np.load(CACHE, mmap_mode="r")[indices], etiquettes


def normaliser(images):
    """Passe les pixels de 0-255 à 0-1."""
    return np.asarray(images, dtype="float32") / 255.0


def main():
    dossier = trouver_dossier()
    print("Images trouvées dans :", dossier)
    chemins, etiquettes, images, illisibles = [], [], [], []
    for numero, classe in enumerate(CLASSES):
        fichiers = sorted((dossier / classe).glob("*.jpg"))
        print(f"  {classe:22s} {len(fichiers)} images")
        for fichier in fichiers:
            try:
                with Image.open(fichier) as img:
                    pixels = np.array(img.convert("RGB"))
                if pixels.shape != (64, 64, 3):
                    raise ValueError(f"taille {pixels.shape}")
            except Exception as erreur:
                illisibles.append(f"{fichier} : {erreur}")
                continue
            chemins.append(f"{classe}/{fichier.name}")
            etiquettes.append(numero)
            images.append(pixels)
    print(f"Total : {len(images)} images lisibles, {len(illisibles)} illisibles")
    print("\n".join(illisibles))

    # Des images identiques dans deux ensembles fausseraient le test : on les compte
    empreintes = Counter(hashlib.md5(p.tobytes()).hexdigest() for p in images)
    print("Copies exactes en trop :", sum(n - 1 for n in empreintes.values()))

    CACHE.parent.mkdir(exist_ok=True)
    np.save(CACHE, np.stack(images))

    if SEPARATION.exists():
        with open(SEPARATION, encoding="utf-8") as f:
            anciens = [l["image"] for l in csv.DictReader(f)]
        if anciens != chemins:
            raise SystemExit("Les images ont changé depuis la création de separation.csv !")
        print("Séparation déjà enregistrée : elle est conservée.")
        return

    # 70 % / 30 %, puis les 30 % coupés en deux ; stratify garde les proportions des classes
    tout = np.arange(len(images))
    y = np.array(etiquettes)
    train, reste = train_test_split(tout, test_size=0.30, stratify=y, random_state=0)
    val, test = train_test_split(reste, test_size=0.50, stratify=y[reste], random_state=0)
    ensemble = np.empty(len(images), dtype=object)
    ensemble[train], ensemble[val], ensemble[test] = "train", "val", "test"
    RESULTATS.mkdir(exist_ok=True)
    with open(SEPARATION, "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["image", "etiquette", "ensemble"])
        ecrivain.writerows(zip(chemins, etiquettes, ensemble))
    print(f"Séparation enregistrée : {len(train)} train, {len(val)} val, {len(test)} test")


if __name__ == "__main__":
    main()

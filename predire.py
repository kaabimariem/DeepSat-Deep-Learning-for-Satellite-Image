"""Étape 5 : reconnaître le terrain d'une image.   python predire.py chemin/image.jpg [--v2]

--v2 : modèle de la version 2 ; l'image reçoit le même traitement que pendant l'entraînement.
"""
import sys

import numpy as np
from PIL import Image

v2 = "--v2" in sys.argv
sys.argv = [a for a in sys.argv if a != "--v2"]
if len(sys.argv) != 2:
    sys.exit("Utilisation : python predire.py chemin/image.jpg [--v2]")
try:
    image = Image.open(sys.argv[1]).convert("RGB").resize((64, 64))
except OSError:
    sys.exit("Image introuvable ou illisible : " + sys.argv[1])

from evaluation import DOSSIER_V2, charger_classifieur, meilleur_modele
from preparation import NOMS, normaliser

if v2:
    from pretraitement import pretraiter
    modele = charger_classifieur(meilleur_modele(DOSSIER_V2), DOSSIER_V2, canaux=4)
    entree = normaliser(pretraiter(np.asarray(image)[None]))
else:
    modele = charger_classifieur(meilleur_modele())
    entree = normaliser(image)[None]
probabilites = modele.predict(entree, verbose=0)[0]
gagnant = probabilites.argmax()
print(f"{NOMS[gagnant]}, confiance {100 * probabilites[gagnant]:.0f} %")

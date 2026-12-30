"""Étape 5 : reconnaître le terrain d'une image.   python predire.py chemin/image.jpg"""
import sys

import numpy as np
from PIL import Image

if len(sys.argv) != 2:
    sys.exit("Utilisation : python predire.py chemin/image.jpg")
try:
    image = Image.open(sys.argv[1]).convert("RGB").resize((64, 64))
except OSError:
    sys.exit("Image introuvable ou illisible : " + sys.argv[1])

from evaluation import charger_classifieur, meilleur_modele
from preparation import NOMS, normaliser

modele = charger_classifieur(meilleur_modele())
probabilites = modele.predict(normaliser(image)[None], verbose=0)[0]
gagnant = probabilites.argmax()
print(f"{NOMS[gagnant]}, confiance {100 * probabilites[gagnant]:.0f} %")

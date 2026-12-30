# Reconnaître et créer des images satellite

Projet de deep learning pour débutant, sur les images satellite EuroSAT. Il contient trois parties :

1. **Traitement d'image** : améliorer le contraste, réduire le bruit, détecter les contours.
2. **Autoencoder** : apprendre à résumer les images sans labels, puis reconnaître le terrain.
3. **GAN** : créer de nouvelles images satellite.

**Question de recherche :** un autoencoder pré-entraîné sans labels aide-t-il à classer des images quand on a très peu de labels ?

**Réponse courte :** un peu, avec 1 % ou 5 % des labels (+3,4 et +2,5 points d'accuracy en moyenne). Avec 10 % des labels, il n'y a pas de différence nette. Avec 100 %, le pré-entraînement n'aide pas (−1,0 point).

## Installation et commandes

Il faut Python et les images EuroSAT RGB (un dossier par classe) dans `data/` ou ailleurs dans le dossier du projet : le script les trouve seul. Le projet a été testé sous Windows 11 avec Python 3.14, sur CPU. Un GPU compatible CUDA est utilisé s'il est disponible, mais ce cas n'a pas été testé.

```powershell
pip install -r requirements.txt

python preparation.py            # 1. vérifie les images, crée la séparation 70/15/15
python traitement.py             # 2. figure du traitement d'image
python entrainement.py --essai   # 3. essai rapide + durée estimée
python entrainement.py           #    autoencoders et classifieurs A, B, C
python evaluation.py             # 4. scores sur le test, tableaux et figures
python gan.py --essai            # 5. essai rapide + durée estimée
python gan.py                    #    entraînement complet du GAN
python evaluer_gan.py            #    qualité et diversité des images créées

# 6. reconnaître une image
python predire.py EuroSAT_RGB\EuroSAT_RGB\Forest\Forest_1004.jpg
```

La dernière commande affiche seulement : `forêt, confiance 70 %`

Sur un processeur Intel Core i5-1145G7 (4 cœurs), l'entraînement des classifieurs avait été estimé à 3,7 h au maximum et celui du GAN a pris 1,9 h. Après une interruption, il suffit de relancer la même commande : ce qui est terminé est conservé.

Keras utilise PyTorch comme moteur. Ce réglage est fait dans `modeles.py`, et TensorFlow n'est pas utilisé.

## Fichiers

| Fichier | Rôle |
|---|---|
| `preparation.py` | trouve et vérifie les images, crée la séparation |
| `traitement.py` | contraste, réduction du bruit, contours |
| `modeles.py` | encoder, autoencoder et classifieurs |
| `entrainement.py` | entraîne les autoencoders et les modèles A, B, C |
| `evaluation.py` | mesure les modèles sur le test, crée les figures |
| `gan.py` | entraîne le GAN et montre ses images |
| `evaluer_gan.py` | mesure la qualité et la diversité des images du GAN |
| `predire.py` | reconnaît le terrain d'une image |
| `resultats/` | séparation, modèles, tableaux, figures et journaux |

## Données

EuroSAT RGB contient 27 000 images de 64 x 64 pixels et 10 classes : culture annuelle, forêt, végétation herbacée, autoroute, zone industrielle, pâturage, culture permanente, zone résidentielle, rivière, mer ou lac.

La vérification n'a trouvé aucune image illisible ni aucune copie exacte. La séparation garde les proportions des classes : 18 900 images d'entraînement, 4 050 de validation et 4 050 de test. Elle est enregistrée dans `resultats/separation.csv` et ne change plus.

## 1. Traitement d'image

![Traitement d'image](resultats/traitement_images.png)

- **Contraste :** on étire les couleurs pour utiliser toute la plage de 0 à 255.
- **Réduction du bruit :** chaque pixel devient une moyenne pondérée de ses voisins (filtre gaussien).
- **Contours :** le filtre de Sobel fait ressortir les endroits où la luminosité change vite, comme les routes.

Pour vérifier le filtre, on a ajouté du bruit à 500 images. L'écart moyen avec l'original passe de **15,9 à 6,4** (sur 255) après filtrage. En contrepartie, l'image devient un peu plus floue.

Ces filtres sont une démonstration séparée. Les réseaux reçoivent les images originales, avec les pixels ramenés entre 0 et 1.

## 2. Autoencoder et classification

### Méthode

L'**autoencoder** compresse une image (12 288 valeurs) en un code de 128 valeurs, puis essaie de la reconstruire. Il apprend sans labels. Sa partie « compression », l'**encoder**, sert ensuite à reconnaître le terrain.

On compare trois modèles qui ont le même encoder et la même tête de classification (softmax, 10 classes) :

| Modèle | Encoder au départ | Ce qui est entraîné avec les labels |
|---|---|---|
| **A** | pré-entraîné par l'autoencoder | tout le réseau |
| **B** | poids aléatoires | tout le réseau |
| **C** | pré-entraîné par l'autoencoder | seulement la tête (encoder gelé) |

Pour que la comparaison soit juste :

- A, B et C reçoivent exactement les mêmes images : 190, 940, 1 890 ou 18 900 labels (1 %, 5 %, 10 %, 100 %). Pour 1 %, 5 % et 10 %, il y a autant d'images dans chaque classe.
- Ils ont les mêmes réglages (Adam, taux d'apprentissage 0,001, lots de 64) et le même budget : 4 000 mises à jour des poids au maximum, avec early stopping sur la validation.
- Tout est répété avec 3 graines, y compris l'autoencoder.
- Le test n'a servi ni à l'entraînement, ni aux réglages, ni au choix du modèle final.

### Résultats sur le test

Moyenne ± écart-type sur 3 graines, en % :

| Labels | A accuracy | B accuracy | C accuracy | A F1 macro | B F1 macro | C F1 macro |
|---|---|---|---|---|---|---|
| 1 % | 43,6 ± 2,6 | 40,2 ± 1,7 | 41,3 ± 2,8 | 42,5 ± 2,5 | 38,7 ± 1,5 | 39,7 ± 2,6 |
| 5 % | 61,5 ± 2,1 | 59,1 ± 3,2 | 46,2 ± 2,8 | 60,7 ± 2,0 | 57,1 ± 3,1 | 44,5 ± 2,7 |
| 10 % | 67,2 ± 2,4 | 67,0 ± 1,4 | 47,2 ± 1,9 | 65,7 ± 2,6 | 65,6 ± 1,4 | 45,3 ± 1,8 |
| 100 % | 81,4 ± 1,5 | 82,4 ± 1,6 | 50,4 ± 2,5 | 80,8 ± 1,4 | 81,7 ± 1,5 | 47,3 ± 3,1 |

![Accuracy selon le pourcentage de labels](resultats/accuracy_selon_labels.png)

Gain du pré-entraînement (accuracy de A moins celle de B, en points) :

| Labels | Graine 0 | Graine 1 | Graine 2 | Moyenne |
|---|---|---|---|---|
| 1 % | +5,8 | +4,0 | +0,3 | **+3,4** |
| 5 % | +1,9 | +4,0 | +1,5 | **+2,5** |
| 10 % | +0,5 | −1,3 | +1,3 | **+0,2** |
| 100 % | −0,9 | −0,7 | −1,4 | **−1,0** |

- **1 % et 5 % :** A dépasse B pour les trois graines, mais le gain est petit et variable. C'est un indice, pas une preuve.
- **10 % :** pas de différence nette.
- **100 % :** le pré-entraînement n'aide pas. A est légèrement derrière B pour les trois graines.
- **C** plafonne vers 50 % : le code appris sans labels ne suffit pas pour bien reconnaître les terrains.

### Images reconstruites

![Images originales et reconstruites](resultats/reconstructions.png)

Les reconstructions sont floues. Les couleurs et les grandes formes sont gardées, mais les routes et les bâtiments disparaissent. Cela peut expliquer les faibles scores de C, mais nous ne l'avons pas démontré.

### Modèle final et erreurs

Le modèle utilisé par `predire.py` est celui qui a la meilleure accuracy de validation : `B_100_g2`, **sans pré-entraînement**, avec tous les labels. Il obtient **83,6 % d'accuracy** et 82,9 % de F1 macro sur le test.

![Matrice de confusion](resultats/matrice_confusion.png)

Il reconnaît très bien la forêt et la mer ou le lac (96 %), mais mal l'autoroute (56 %). Confusions les plus fréquentes :

| Vrai terrain | Pris pour | Images |
|---|---|---|
| autoroute | rivière | 59 sur 375 |
| culture permanente | végétation herbacée | 57 sur 375 |
| végétation herbacée | culture permanente | 44 sur 450 |
| autoroute | culture permanente | 33 sur 375 |
| autoroute | végétation herbacée | 32 sur 375 |

Une route et une rivière forment toutes deux une longue bande sur l'image, ce qui peut expliquer la première confusion.

## 3. GAN

### Méthode

Un GAN fait jouer deux réseaux l'un contre l'autre :

- le **générateur**, comme un faussaire, transforme 100 nombres au hasard en une image ;
- le **discriminateur**, comme un policier, essaie de distinguer les vraies images des fausses.

Notre GAN est un petit DCGAN, c'est-à-dire un GAN fait de couches convolutionnelles. Il a été entraîné pendant 30 epochs sur les 18 900 images d'entraînement, sans labels. Ses images ne servent pas à entraîner les classifieurs.

### Résultats

Les mêmes 10 tirages au hasard, au fil de l'entraînement :

![Évolution du GAN](resultats/gan/gan_evolution.png)

Des images créées, et la vraie image d'entraînement la plus proche de chacune :

![Images créées par le GAN](resultats/gan/gan_images.png)

Mesures sur 1 000 images créées et 1 000 vraies images de validation :

| Mesure | Créées | Vraies |
|---|---|---|
| Écart moyen entre deux images (diversité) | 0,154 | 0,186 |
| Différence entre pixels voisins (netteté) | 0,025 | 0,023 |
| Distance à l'image d'entraînement la plus proche | 0,049 | 0,051 |

- **Qualité : limitée.** Les couleurs et certaines textures ressemblent à des champs, des forêts ou de l'eau. Mais on ne voit ni route, ni rivière, ni bâtiment net, et un quadrillage artificiel reste visible. Ce quadrillage augmente la mesure de netteté : elle ne prouve donc pas que les images sont réalistes.
- **Diversité : correcte, mais inférieure à la réalité.** Le générateur ne répète pas toujours la même image. L'écart moyen entre images est environ 17 % plus faible que pour les vraies.
- **Terrains manquants.** Le classifieur final ne voit presque pas de zones industrielles (0,7 %, contre 9,5 % pour les vraies images) ni de rivières (3,1 % contre 12,3 %). C'est une indication seulement, car il n'a pas été entraîné sur de fausses images.
- **Copie : aucun signe.** Les images créées ne sont pas nettement plus proches des images d'entraînement que de vraies images jamais vues.

## Limites

- Trois graines seulement : les petits écarts entre A et B sont à prendre avec prudence.
- L'early stopping utilise 4 050 images de validation avec leurs labels. Dans un vrai cas avec 190 labels, on n'en aurait pas autant.
- Les trois autoencoders et certains modèles entraînés avec 100 % des labels ont atteint la limite de leur budget. Un entraînement plus long pourrait changer les scores.
- Les réseaux sont petits, sans augmentation de données, et les réglages n'ont pas été optimisés.
- Des images différentes peuvent venir de lieux voisins. Le test peut donc être plus facile que des images d'une nouvelle région.
- La confiance affichée est la probabilité donnée par le réseau, pas une garantie. Exemple constaté : `Highway_1023.jpg`, une autoroute, est annoncée « rivière, confiance 69 % ».
- `predire.py` choisit toujours un des 10 terrains, même si l'image n'est pas une image satellite.
- Le GAN n'a été entraîné qu'une fois, avec une seule graine. Les mesures utilisées sont simples et ne remplacent pas un score standard comme le FID.

## Source et licence

Les données EuroSAT sont distribuées sous **licence MIT**.

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing. Dépôt : <https://github.com/phelber/EuroSAT>

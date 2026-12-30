# DeepSat-Image-Analysis : reconnaître et créer des images satellite

Projet de deep learning pour débutant, sur les images satellite EuroSAT. Il contient trois parties :

1. **Traitement d'image** : améliorer le contraste, réduire le bruit, détecter les contours.
2. **Autoencoder** : apprendre à résumer les images sans labels, puis reconnaître le terrain.
3. **GAN** : créer de nouvelles images satellite.

**Question de recherche :** un autoencoder pré-entraîné sans labels aide-t-il à classer des images quand on a très peu de labels ?

**Réponse courte :** un peu, avec 1 % ou 5 % des labels (+3,4 et +2,5 points d'accuracy en moyenne). Avec 10 % des labels, il n'y a pas de différence nette. Avec 100 %, le pré-entraînement n'aide pas (−1,0 point).

**Version 2 :** les images sont maintenant traitées **avant** l'entraînement (contraste, filtre gaussien, Sobel) et le GAN a été refait. Avec 1 % des labels, l'accuracy passe de 43,6 % à 55,7 %, et le GAN crée des images nettement plus proches des vraies. Voir [Version 2](#version-2--traitement-avant-lentraînement-et-gan-amélioré). La version 1 est conservée et fonctionne toujours : les parties 1 à 3 la décrivent.

## Pipeline

```text
EuroSAT RGB (27 000 images)
        |
preparation.py : vérification, séparation 70/15/15
        |
        +-- Version 1 : images originales (3 canaux)
        |      +-- entrainement.py : autoencoders, puis classifieurs A, B, C --> evaluation.py
        |      +-- gan.py : GAN ------------------------------------------> evaluer_gan.py
        |
        +-- pretraitement.py : contraste, gaussien, Sobel
               |
               +-- Version 2 : images traitées (4 canaux)
                      +-- entrainement.py --pretraitement --> evaluation.py --pretraitement
                      +-- gan_ameliore.py : GAN V2 --------> comparer_gan.py (V1 contre V2)
```

`predire.py` utilise le meilleur classifieur de la version 1, ou celui de la version 2 avec `--v2`.

## Installation

Le projet a été testé sous Windows 11 avec **Python 3.14**, sur CPU. Un GPU compatible CUDA est utilisé par `entrainement.py` s'il est disponible, mais ce cas n'a pas été testé.

1. Ouvrir un terminal dans le dossier du projet et installer les bibliothèques, dans les versions testées :

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Télécharger `EuroSAT_RGB.zip` (95 Mo) depuis [Zenodo](https://zenodo.org/records/7711810), le placer dans le dossier du projet, puis :

```powershell
Expand-Archive EuroSAT_RGB.zip     # crée EuroSAT_RGB\EuroSAT_RGB\ avec un dossier par classe
python preparation.py              # vérifie les images, crée data/images.npy (332 Mo)
python pretraitement.py            # traite les images, crée data/images_pretraitees.npy (442 Mo)
```

Les données ne sont pas dans le dépôt, car ces fichiers sont trop gros pour GitHub. La séparation `resultats/separation.csv` est fournie : elle est réutilisée telle quelle.

## Utiliser les modèles fournis (sans entraînement)

```powershell
python predire.py EuroSAT_RGB\EuroSAT_RGB\Forest\Forest_1004.jpg        # version 1
python predire.py EuroSAT_RGB\EuroSAT_RGB\Forest\Forest_1004.jpg --v2   # version 2
python tests_v2.py                                                      # 8 vérifications
python traitement.py                                                    # figure du traitement d'image
python evaluer_gan.py                                                   # mesures du GAN V1
python comparer_gan.py                                                  # GAN V1 contre GAN V2
```

Les trois dernières commandes réécrivent leurs fichiers dans `resultats/`.

**Modèles fournis dans le dépôt :**

| Fichier dans `resultats/` | Contenu |
|---|---|
| `modeles/B_100_g2.weights.h5` | classifieur final de la version 1 |
| `modeles/A_001_g0.weights.h5` | classifieur utilisé par les tests |
| `modeles/autoencoder_g0.weights.h5` | autoencoder de la version 1 |
| `gan/gan.pt` | GAN de la version 1 |
| `modeles_v2/A_100_g2.weights.h5` | classifieur final de la version 2 |
| `modeles_v2/autoencoder_g0.weights.h5` | autoencoder de la version 2 |
| `gan_v2/gan.pt` | GAN de la version 2 |

Les autres poids (environ 840 Mo) ne sont pas dans le dépôt. `evaluation.py` a besoin de **tous** les poids : il ne fonctionne donc qu'après un entraînement complet. Les scores de tous les modèles sont fournis dans les fichiers `.csv`.

## Tout réentraîner

**Attention :** les scripts sautent les entraînements déjà terminés, repérés par leur fichier `.json` ou `gan.pt`. Pour repartir de zéro, il faut d'abord déplacer `resultats/modeles/`, `resultats/modeles_v2/`, `resultats/gan/` et `resultats/gan_v2/` hors du projet.

```powershell
# Version 1
python entrainement.py --essai   # essai rapide + durée estimée
python entrainement.py           # autoencoders et classifieurs A, B, C
python evaluation.py             # scores sur le test, tableaux et figures
python gan.py --essai            # essai rapide + durée estimée
python gan.py                    # entraînement complet du GAN
python evaluer_gan.py            # qualité et diversité des images créées

# Version 2 (n'écrase aucun résultat de la version 1)
python entrainement.py --pretraitement   # dans resultats/modeles_v2/
python evaluation.py --pretraitement     # dans resultats/evaluation_v2/
python gan_ameliore.py                   # dans resultats/gan_v2/
python comparer_gan.py                   # ancien GAN contre nouveau GAN
```

Pour l'image `Forest_1004.jpg`, `predire.py` affiche `forêt, confiance 70 %` en version 1 et `forêt, confiance 58 %` en version 2.

Sur un processeur Intel Core i5-1145G7 (4 cœurs), l'entraînement des classifieurs avait été estimé à 3,7 h au maximum et celui du GAN a pris 1,9 h. Après une interruption, il suffit de relancer la même commande : ce qui est terminé est conservé. Pour la version 2, le GAN a pris environ 3,3 h, puis les autoencoders et les classifieurs environ 2,3 h.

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
| `pretraitement.py` | version 2 : contraste, gaussien et Sobel avant l'entraînement |
| `gan_ameliore.py` | version 2 : nouveau générateur et nouveau discriminateur |
| `comparer_gan.py` | compare les deux GAN avec les mêmes mesures |
| `tests_v2.py` | vérifie dimensions, normalisation, absence de fuite, version 1 intacte |
| `sauvegarde_v1/` | code d'origine (à consulter, pas à exécuter depuis ce dossier) et empreintes SHA-256 des résultats de la version 1 |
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

Dans la version 1, ces filtres sont une démonstration séparée : les réseaux reçoivent les images originales, avec les pixels ramenés entre 0 et 1. Dans la version 2, ils sont appliqués avant l'entraînement.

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

## Version 2 : traitement avant l'entraînement et GAN amélioré

### Traitement des images

![Images avant et après traitement](resultats/pretraitement_v2.png)

Chaque image passe par trois étapes, puis entre dans les réseaux avec **4 canaux** (64 x 64 x 4) :

1. **Contraste :** la luminosité est étirée, avec un gain limité à 2. Sans cette limite, une mer unie deviendrait du bruit.
2. **Filtre gaussien** léger (sigma 0,6) : à cette taille, un flou plus fort efface les routes.
3. **Sobel :** les contours forment le 4e canal. Ils complètent les couleurs, ils ne les remplacent pas.

**Pas de fuite de données :** chaque image est traitée seule, avec des réglages fixes. Rien n'est calculé sur l'ensemble des images. L'entraînement, la validation, le test et `predire.py --v2` utilisent la même fonction, et la séparation 70/15/15 n'a pas changé.

### Autoencoder et classification

Mêmes images de test, mêmes graines, même budget que la version 1. Accuracy sur le test, moyenne ± écart-type sur 3 graines, en % :

| Labels | A v1 | A v2 | B v1 | B v2 | C v1 | C v2 |
|---|---|---|---|---|---|---|
| 1 % | 43,6 ± 2,6 | **55,7 ± 1,7** | 40,2 ± 1,7 | 49,6 ± 1,3 | 41,3 ± 2,8 | 45,6 ± 1,2 |
| 5 % | 61,5 ± 2,1 | **67,5 ± 1,4** | 59,1 ± 3,2 | 63,5 ± 1,4 | 46,2 ± 2,8 | 53,8 ± 2,9 |
| 10 % | 67,2 ± 2,4 | **71,6 ± 0,7** | 67,0 ± 1,4 | 67,5 ± 0,8 | 47,2 ± 1,9 | 56,4 ± 3,0 |
| 100 % | 81,4 ± 1,5 | **83,7 ± 0,3** | 82,4 ± 1,6 | 83,1 ± 0,4 | 50,4 ± 2,5 | 60,5 ± 3,1 |

![Accuracy de la version 2](resultats/evaluation_v2/accuracy_selon_labels.png)

Gain du pré-entraînement (A moins B, en points) :

| Labels | Version 1 | Version 2 | Graines de la version 2 |
|---|---|---|---|
| 1 % | +3,4 | **+6,0** | +6,3 / +5,6 / +6,2 |
| 5 % | +2,5 | **+4,0** | +5,0 / +3,6 / +3,5 |
| 10 % | +0,2 | **+4,1** | +5,1 / +3,3 / +3,8 |
| 100 % | −1,0 | +0,5 | −0,1 / +0,3 / +1,3 |

- Le traitement aide surtout quand il y a **peu de labels**, et le pré-entraînement devient plus utile : jusqu'à 10 % des labels, A dépasse B pour les trois graines.
- Avec tous les labels, le gain est faible. Le modèle final de la version 2 (`A_100_g2`, choisi sur la validation) obtient **84,0 %** d'accuracy, contre 83,6 % en version 1.
- **Les reconstructions ne sont pas meilleures.** L'erreur sur les couleurs représente environ 15 à 16 % des variations des images, contre 12 % en version 1 (calcul fait pendant le projet, mais non enregistré dans `resultats/`). Les images traitées sont plus contrastées et l'autoencoder doit aussi reconstruire les contours, avec le même code de 128 valeurs.

### GAN amélioré

| | Version 1 | Version 2 | Pourquoi |
|---|---|---|---|
| Images apprises | originales | traitées | demandé pour la version 2 |
| Générateur | `Conv2DTranspose` | agrandissement puis convolution | supprime le quadrillage |
| Discriminateur | image | image + contours Sobel | fait attention aux contours |
| Stabilité | dropout | normalisation spectrale | discriminateur moins brutal |
| Diversité | aucune aide | comparaison des images du lot | démasque les images répétées |
| Perte | entropie croisée | hinge | souvent plus stable |
| Taux d'apprentissage | 0,0002 / 0,0002 | 0,0002 / 0,001 | discriminateur freiné, donc plus rapide |
| Images créées avec | derniers poids | moyenne des poids (EMA) | lisse les variations |
| Rotations au hasard | non | oui | vu du ciel, il n'y a pas de « haut » |

Les deux GAN ont eu 30 epochs. Pour comparer dans le même domaine, les images de l'ancien GAN reçoivent aussi le traitement. Mesures sur 4 000 images créées par GAN, face aux images de **test** :

| Mesure | Ancien GAN | Nouveau GAN | Vraies images |
|---|---|---|---|
| Distance de Fréchet (petit = mieux) | 149,7 | **9,4** | 5,0 |
| Même distance, jugée par le classifieur de la version 2 | 182,6 | **6,8** | 1,9 |
| Écart de spectre, repère le quadrillage (petit = mieux) | 0,451 | **0,119** | 0,015 |
| Diversité | 0,216 | **0,235** | 0,267 |
| Distance à l'image d'entraînement la plus proche | 0,096 | 0,093 | 0,097 |

La première ligne utilise le classifieur de la version 1, entraîné sur des images **originales**. Il se trompe beaucoup sur les images traitées : il ne reconnaît la forêt que dans 0,1 % des vraies images traitées, contre 11,9 % des mêmes images sans traitement. La deuxième ligne, avec le classifieur de la version 2, est donc plus adaptée.

L'ancien GAN n'a pas appris à créer des images traitées, ce qui le désavantage dans ce tableau. Dans son propre domaine (images originales), sa distance de Fréchet est de **80,1**, contre 2,6 pour de vraies images. Le nouveau GAN n'a pas de score dans ce domaine : l'écart entre 149,7 et 9,4 ne mesure donc pas seulement le progrès de l'architecture.

![Comparaison des deux GAN](resultats/gan_v2/comparaison.png)

- **Qualité :** le quadrillage n'est plus visible. On voit des limites entre terre et eau et des formes de champs, mais toujours **pas de route ni de bâtiment net**.
- **Diversité :** meilleure, mais encore sous celle des vraies images.
- **Copie :** aucun signe.
- La distance de Fréchet suit la formule du FID, mais avec les classifieurs de ce projet : elle ne se compare **pas** aux FID publiés.

![Évolution du nouveau GAN](resultats/gan_v2/gan_evolution.png)

Cette figure commence à l'epoch 5 : les images de l'epoch 1 n'ont pas été conservées.

**Erreur trouvée en route.** Au début, les images de la moyenne des poids utilisaient les statistiques BatchNorm d'un autre réseau, et sortaient ternes. Avec les bonnes statistiques, le même modèle à l'epoch 10 passe d'une distance de Fréchet de 620 à 20 sur la validation (mesure notée pendant le projet, mais non enregistrée dans `resultats/`). Un premier entraînement avait été arrêté à l'epoch 5 à cause de cette erreur ; son journal est gardé dans `resultats/gan_v2_abandonne/`. Un test vérifie maintenant ce point.

## Limites

Version 2 :

- Le traitement et la nouvelle architecture du GAN ont été changés ensemble. On ne sait pas lequel explique le plus le progrès.
- Le nouveau GAN n'a été entraîné qu'une fois, avec une seule graine.
- Le classifieur de la version 1 est peu fiable sur les images traitées, donc la distance de Fréchet calculée avec lui aussi.
- Il crée des images **traitées** (contrastées et un peu lissées), pas des images satellite brutes.
- Les réglages du traitement (gain, sigma) ont été choisis à l'œil, sans recherche systématique.

Version 1 et projet en général :

- Trois graines seulement : les petits écarts entre A et B sont à prendre avec prudence.
- L'early stopping utilise 4 050 images de validation avec leurs labels. Dans un vrai cas avec 190 labels, on n'en aurait pas autant.
- Les trois autoencoders et certains modèles entraînés avec 100 % des labels ont atteint la limite de leur budget. Un entraînement plus long pourrait changer les scores.
- Les réseaux sont petits, sans augmentation de données, et les réglages n'ont pas été optimisés.
- Des images différentes peuvent venir de lieux voisins. Le test peut donc être plus facile que des images d'une nouvelle région.
- La confiance affichée est la probabilité donnée par le réseau, pas une garantie. Exemple constaté : `Highway_1023.jpg`, une autoroute, est annoncée « rivière, confiance 69 % ».
- `predire.py` choisit toujours un des 10 terrains, même si l'image n'est pas une image satellite.
- Le GAN n'a été entraîné qu'une fois, avec une seule graine. Les mesures utilisées sont simples et ne remplacent pas un score standard comme le FID.

## Outils utilisés

- **Bibliothèques :** Keras, PyTorch, NumPy, scikit-learn, Pillow et Matplotlib.
- **Intelligence artificielle :** Claude Code (Anthropic) et l'outil graphify ont servi à auditer le projet, à le nettoyer et à mettre à jour ce README.

## Source et licence

Les données EuroSAT sont distribuées sous **licence MIT**.

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing. Dépôt : <https://github.com/phelber/EuroSAT>

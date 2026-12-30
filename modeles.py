"""Étape 2 : les réseaux de neurones (encoder, autoencoder, classifieur)."""
import os
import sys
import warnings

os.environ["KERAS_BACKEND"] = "torch"  # à définir AVANT d'importer keras
sys.modules["tensorflow"] = None       # Keras ne chargera pas TensorFlow, même s'il est installé

import keras
from keras import layers

# On ne recharge que les poids, pas l'état de l'optimiseur : cet avertissement est sans importance
warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")

TAILLE_CODE = 128  # taille du bottleneck : 12 288 nombres (64x64x3) résumés en 128


def creer_encoder(canaux=3):
    """Image 64x64 (3 canaux, ou 4 avec le prétraitement) -> code de 128 nombres."""
    return keras.Sequential([
        keras.Input((64, 64, canaux)),
        layers.Conv2D(32, 3, strides=2, padding="same", activation="relu"),   # 32x32
        layers.Conv2D(64, 3, strides=2, padding="same", activation="relu"),   # 16x16
        layers.Conv2D(128, 3, strides=2, padding="same", activation="relu"),  # 8x8
        layers.Flatten(),
        layers.Dense(TAILLE_CODE, activation="relu"),                         # bottleneck
    ], name="encoder")


def creer_autoencoder(canaux=3):
    """Encoder + decoder. Le decoder reconstruit l'image à partir du code."""
    encoder = creer_encoder(canaux)
    decoder = keras.Sequential([
        keras.Input((TAILLE_CODE,)),
        layers.Dense(8 * 8 * 128, activation="relu"),
        layers.Reshape((8, 8, 128)),
        layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu"),    # 16x16
        layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu"),    # 32x32
        layers.Conv2DTranspose(canaux, 3, strides=2, padding="same", activation="sigmoid"),  # 64x64
    ], name="decoder")
    autoencoder = keras.Sequential([keras.Input((64, 64, canaux)), encoder, decoder])
    autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return autoencoder, encoder


def creer_classifieur(modele, poids_encoder=None, canaux=3):
    """A : pré-entraîné et ajusté / B : poids aléatoires / C : pré-entraîné et gelé."""
    encoder = creer_encoder(canaux)
    if modele in ("A", "C"):
        encoder.set_weights(poids_encoder)
    encoder.trainable = modele != "C"
    classifieur = keras.Sequential([
        keras.Input((64, 64, canaux)),
        encoder,
        layers.Dense(10, activation="softmax"),  # la même tête pour A, B et C
    ])
    classifieur.compile(optimizer=keras.optimizers.Adam(1e-3),
                        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return classifieur

# Utiliser un autoencodeur depuis Python

Le module charge les modèles de `data/models/` à partir du répertoire de travail.
Lance les commandes suivantes depuis la racine du projet avec le même interpréteur
Python pour la compilation et l'exécution.

## Compilation sous PowerShell

```powershell
cmake -S . -B build/python -DBUILD_PYTHON_BINDINGS=ON -DNETWORKMANAGER_BUILD_APP=ON -DBUILD_TESTING=ON
cmake --build build/python --config Release
ctest --test-dir build/python -C Release --output-on-failure
$env:PYTHONPATH = (Resolve-Path build/python/Release).Path
```

CMake réutilise une installation existante de pybind11, y compris celle de `build/python-deps`. Si aucune installation n'est détectée, il utilise le pip de l'interpréteur sélectionné pour installer pybind11 3.1.0 dans `build/python/_deps/python`. Cette étape nécessite une connexion ou un cache pip disponible. Elle laisse l'environnement Python global intact.

Pour choisir l'interpréteur, ajouter `"-DPython_EXECUTABLE=C:/Python314/python.exe"` en adaptant le chemin. Pour compiler hors ligne avec une installation existante, ajouter `-DPYBIND11_AUTO_INSTALL=OFF` et `"-Dpybind11_DIR=<dossier contenant pybind11Config.cmake>"`. Avec un fichier wheel local, on peut aussi exécuter `python -m pip install --no-index --no-deps --target build/python-deps chemin/vers/pybind11-3.1.0-py3-none-any.whl` avant la configuration.

Avec Visual Studio, le fichier `.pyd` est dans `build/python/Release`.
Si aucun autoencodeur MNIST n'est encore enregistré, cette commande entraîne
un modèle sur 160 images pendant une époque et l'ajoute au catalogue.

```powershell
.\build\python\Release\networkmanager_app.exe mnist 160 1
```

## Charger et utiliser le dernier autoencodeur MNIST

```python
from pathlib import Path
from AutoEncoder import AutoEncoder, SGD, MSE, SgdConfig

names = AutoEncoder.viewModels()
print(list(enumerate(names)))
model_id = max(i for i, name in enumerate(names) if name == "mnist_autoencoder")
model = AutoEncoder(model_id, SGD(0.01), MSE(), SgdConfig(0.01))

with Path("data/mnist/t10k-images.idx3-ubyte").open("rb") as images:
    images.seek(16)
    image = [pixel / 255 for pixel in images.read(784)]

latent = model.encode(image)
reconstruction = model.decode(latent)
assert reconstruction == model.predict(image)
```

`AutoEncoder(model_id)` utilise SGD avec un taux de 0,01 et la MSE.
La configuration `SgdConfig` détermine le taux effectif.
Les indices commencent à zéro. Pour les anciens modèles sans indice de couche
latente, le chargeur choisit la première couche cachée de taille minimale.
Utilise `AutoEncoder(model_id, latent_layer=1)` pour sélectionner la deuxième couche.

Pour reprendre l'entraînement, passe à `model.train(inputs, batch_size=16, epochs=1)`
une liste plate d'images d'entraînement normalisées et concaténées. Chaque image
sert de cible à sa propre reconstruction. Les images CIFAR-10 contiennent 3 072
valeurs dans l'ordre des plans rouge, vert et bleu. `model.exportModel()` ajoute
une nouvelle entrée au catalogue. `model.importModel(id)` recharge une entrée existante.

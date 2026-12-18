# AI-MicroGrad

Projet éducatif en **C++17** consacré à la différentiation automatique et à l'entraînement de réseaux de neurones. Le moteur `micrograd` fournit le graphe de calcul, `neural` y construit les couches et `training` gère l'entraînement en mini-batchs. Le module `networkmanager` réunit le réseau et son trainer dans un même objet pour entraîner le modèle et prédire sur de nouvelles entrées.

Le réseau et sa loss sont construits une fois. Les exemples suivants modifient les feuilles d'entrée et les valeurs attendues, puis réutilisent les mêmes opérations pour les passes forward et backward. Le calcul utilise des `double` et la bibliothèque standard C++.

## Organisation

| Dossier | Contenu et rôle |
| --- | --- |
| [`micrograd/`](micrograd/README.md) | `Value`, `GraphManager`, opérations scalaires, activations et rétropropagation. |
| [`neural/`](neural/include/network.hpp) | `Neurone`, `Layer`, `Network` et activation configurable par couche. |
| [`training/`](training/README.md) | `Loss` avec MSE, `Optimizer` avec SGD et `Trainer` pour l'apprentissage par mini-batchs. |
| [`networkmanager/`](networkmanager/README.md) | `ML::NetworkManager` possède le réseau et son trainer. Il expose `train()` et `predict()`. |

| Fichier | Rôle |
| --- | --- |
| `CMakeLists.txt` | Configuration du projet et des bibliothèques `micrograd`, `neural`, `training` et `networkmanager`. |
| `neural/CMakeLists.txt` | Configuration de la bibliothèque `neural`, appelée depuis la racine. |
| `micrograd/tests/test.cpp` | Dix scénarios de test du moteur. |
| `neural/test/test.cpp` | Deux scénarios de test du réseau ; adaptation à l'API par itérateurs encore nécessaire. |
| `training/include/` | Interfaces publiques `loss.hpp`, `optimizer.hpp` et `trainer.hpp`. |
| `training/src/` | Implémentations de la loss, de l'optimiseur et de la boucle d'entraînement. |
| `networkmanager/include/NetworkManager.hpp` | Interface de haut niveau `ML::NetworkManager`. |
| `networkmanager/src/NetworkManager.cpp` | Délégation de l'entraînement et de la prédiction. |

Les classes du moteur appartiennent à `MICROGRAD`, celles du réseau à `NEURAL`, et les classes de perte, d'optimisation et d'entraînement à **`TRAINING`**. Le gestionnaire appartient au namespace `ML`. Les anciens dossiers séparés `loss/` et `optimizer/` ne sont plus utilisés.

## Fonctionnalités

- Opérations scalaires `+`, `-`, `*` et `/`, avec différentiation automatique en mode inverse.
- Activations `tanh` et GeLU exacte ; une activation par couche, couche de sortie comprise.
- Réseaux entièrement connectés, collecte des poids et des biais et réutilisation des entrées du graphe.
- MSE moyennée sur les coordonnées de sortie d'un sample.
- SGD configurable, avec coefficient de normalisation appliqué aux gradients.
- Données d'entrée et cibles dans deux vecteurs plats.
- Accumulation des gradients dans un batch, puis une mise à jour normalisée par son nombre réel de samples.
- Traitement du dernier batch incomplet, sans création d'un nouveau graphe pour chaque sample.
- Interface unifiée `ML::NetworkManager` pour entraîner et prédire avec le même modèle.

## Compiler

### Prérequis

- CMake **3.20 ou supérieur**.
- Un compilateur compatible **C++17**, par exemple GCC, Clang ou MSVC.
- Un outil de build compatible avec le générateur choisi : Make, Ninja ou les outils Visual Studio.

Toutes les commandes suivantes sont à exécuter depuis la racine du dépôt. Utiliser de préférence un nouveau répertoire de build lors du passage à cette organisation.

### Bibliothèques C++

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=ON -DNETWORKMANAGER_BUILD=ON
cmake --build build --config Release
```

La configuration par défaut construit cinq bibliothèques statiques. Pour compiler aussi l'application et le module Python `AutoEncoder`, suivre le [guide des bindings](bindings/README.md).

| Cible | Sources | Dépendance publique |
| --- | --- | --- |
| `micrograd` | `micrograd/src/value.cpp`, `graphmanager.cpp`, `normal.cpp` | Bibliothèque standard C++. |
| `neural` | `neural/src/neurone.cpp`, `connectionstrategy.cpp`, `layer.cpp`, `layerfactory.cpp`, `network.cpp` | `micrograd`. |
| `loader` | `loader/src/networkressourcebridge.cpp`, `ressourcemanager.cpp` | `neural`. |
| `training` | `training/src/loss.cpp`, `optimizer.cpp`, `trainer.cpp` | `neural`, puis `micrograd` par transitivité. |
| `networkmanager` | `networkmanager/src/NetworkManager.cpp`, `AutoEncoder.cpp`, `persistence.cpp` si `LOADER_BUILD=ON` | `training`. La persistance utilise aussi `loader` en privé. |

`main.cpp` et les fichiers de tests ne font pas partie de ces bibliothèques.

### Moteur seul

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=OFF -DTRAINING_BUILD=OFF -DNETWORKMANAGER_BUILD=OFF
cmake --build build-core --config Release
```

### Réseau sans entraînement

```sh
cmake -S . -B build-neural -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=OFF -DNETWORKMANAGER_BUILD=OFF
cmake --build build-neural --config Release
```

### Réseau et entraînement sans gestionnaire

```sh
cmake -S . -B build-training -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=ON -DNETWORKMANAGER_BUILD=OFF
cmake --build build-training --config Release
```

### Options CMake

| Option | Valeur initiale | Effet |
| --- | --- | --- |
| `NEURAL_BUILD` | `ON` | Construit la bibliothèque `neural`. |
| `LOADER_BUILD` | Valeur initiale de `NEURAL_BUILD` | Active la sauvegarde et le chargement des modèles. |
| `TRAINING_BUILD` | Valeur de `NEURAL_BUILD` lors de la première configuration | Construit `training`. Nécessite `NEURAL_BUILD=ON`. |
| `NETWORKMANAGER_BUILD` | Valeur de `TRAINING_BUILD` lors de la première configuration | Construit `networkmanager`. Nécessite `TRAINING_BUILD=ON`. |
| `NETWORKMANAGER_BUILD_APP` | `OFF` | Construit `networkmanager_app`. Nécessite `NETWORKMANAGER_BUILD=ON` et `LOADER_BUILD=ON`. |
| `BUILD_PYTHON_BINDINGS` | `OFF` | Construit le module `AutoEncoder`. Nécessite les mêmes bibliothèques que l'application, Python 3 avec ses fichiers de développement et pybind11. |
| `BUILD_TESTING` | `OFF` | Construit et enregistre les tests existants des modules activés. |
| `MICROGRAD_BUILD_EXAMPLE` | `OFF` | Construit la démonstration `micrograd_demo`. |

Les anciennes options `LOSS_BUILD` et `OPTIMIZER_BUILD`, ainsi que les anciennes cibles `loss` et `optimizer`, sont remplacées par **`TRAINING_BUILD` et `training`**. La loss et l'optimiseur restent des classes distinctes, mais appartiennent désormais à la même bibliothèque de compilation que le trainer.

CMake conserve les options dans son cache. Désactiver un module ne réécrit pas une option dépendante déjà enregistrée : préciser les options des modules concernés lors d'un changement de configuration. La chaîne de dépendances est `networkmanager_app → networkmanager → training → neural → micrograd`. Les combinaisons incompatibles sont rejetées à la configuration.

Avec Make ou Ninja, `CMAKE_BUILD_TYPE` sélectionne la configuration. Avec Visual Studio ou un autre générateur multi-configuration, la sélection se fait avec `--config Release` ou `--config Debug` lors du build, puis `-C` avec CTest.

## Utiliser les bibliothèques dans une application

Pour utiliser `ML::NetworkManager` dans une application, intégrer le dépôt comme sous-projet et lier la cible `networkmanager`.

```cmake
add_subdirectory(chemin/vers/AI-MicroGrad ai-micrograd-build)
add_executable(mon_application main.cpp)
target_link_libraries(mon_application PRIVATE networkmanager)
```

Adapter le chemin au dépôt. CMake transmet à l'application les chemins d'inclusion publics, l'exigence C++17 et les bibliothèques `training`, `neural` et `micrograd`. Pour assembler soi-même le réseau et son trainer, lier directement la cible `training`.

Pour une application de prédiction seulement, lier `neural`. Pour utiliser uniquement le moteur scalaire, lier `micrograd`. Les headers du moteur sont alors accessibles avec `value.hpp` et `graphmanager.hpp`.

### Compiler l'application MNIST et CIFAR-10

Le dépôt fournit `main.cpp`, `mnist_loader.hpp` et `cifar10_loader.hpp`. L'application accepte `mnist` ou `cifar10`, puis le nombre d'images et le nombre d'époques en option.

```sh
cmake -S . -B build-app -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=ON -DNETWORKMANAGER_BUILD=ON -DNETWORKMANAGER_BUILD_APP=ON
cmake --build build-app --config Release --target networkmanager_app
```

Depuis la racine du projet, ces commandes entraînent un autoencodeur sur 160 images pendant une époque et l'enregistrent dans `data/models/`.

- Sous Linux ou WSL avec un générateur mono-configuration, lancer `./build-app/networkmanager_app mnist 160 1`.
- Sous Windows avec Visual Studio, lancer `.\build-app\Release\networkmanager_app.exe mnist 160 1`.

Pour d'autres générateurs, l'emplacement de l'exécutable peut différer. La bibliothèque `networkmanager` ne charge pas les fichiers MNIST elle-même.

## Entraîner et prédire avec NetworkManager

Cet exemple construit un réseau à deux entrées et une sortie. Il entraîne le modèle sur trois exemples par lots de deux, puis prédit la sortie pour une nouvelle paire de valeurs.

```cpp
#include "NetworkManager.hpp"
#include <iostream>
#include <vector>

int main() {
    const double learning_rate = 0.05;
    ML::NetworkManager manager(
        {3, 1}, {0.0, 0.0},
        {NEURAL::tanhActivFunc{}, NEURAL::tanhActivFunc{}},
        TRAINING::SGD{learning_rate}, TRAINING::MSE{}, TRAINING::SgdConfig{learning_rate}
    );

    std::vector<double> inputs{0.0, 0.0, 0.5, 0.0, 0.0, 0.5};
    const std::vector<double> expected{0.0, 0.5, 0.5};
    manager.train(inputs, expected, 2);

    const auto prediction = manager.predict({0.25, 0.25});
    std::cout << prediction.front() << '\n';
}
```

Chaque appel à `train()` parcourt le dataset une fois. Réutiliser le même gestionnaire pour poursuivre l'entraînement. `predict()` reçoit les valeurs d'un seul exemple et renvoie un `std::vector<double>` contenant une valeur par neurone de sortie.

Pour dix epochs, répéter l'appel sur le même objet :

```cpp
for (int epoch = 0; epoch < 10; ++epoch) {
    manager.train(inputs, expected, 2);
}
```

Consulter le [README de NetworkManager](networkmanager/README.md) pour le détail du constructeur, les données à plat, la prédiction et l'utilisation avec MNIST.

## Exemple d'utilisation du Trainer

Cet exemple montre l'assemblage de l'API ; un seul passage sur le dataset n'est pas présenté comme une garantie d'apprentissage du problème.

```cpp
#include <iostream>
#include <vector>
#include "training/include/trainer.hpp"

int main() {
    NEURAL::Network network(
        {3, 1},
        {0.0, 0.0},
        {NEURAL::tanhActivFunc{}, NEURAL::tanhActivFunc{}}
    );

    const double learning_rate = 0.05;
    TRAINING::Trainer trainer(
        network,
        TRAINING::SGD{learning_rate},
        TRAINING::MSE{},
        TRAINING::SgdConfig{learning_rate}
    );

    const std::vector<double> inputs{
        0.0, 0.0,
        0.0, 1.0,
        1.0, 0.0,
        1.0, 1.0
    };
    const std::vector<double> expected{-1.0, 1.0, 1.0, -1.0};

    trainer.train(network, inputs, expected, 2);

    const std::vector<double> sample{0.0, 1.0};
    network.setInputs(sample.cbegin(), sample.cend());
    std::cout << network.predict().front() << '\n';
}
```

Le constructeur de `Network` déduit la dimension d'entrée du deuxième argument. **`{3, 1}` décrit uniquement les couches calculatoires**, soit trois neurones puis une sortie ; la dimension d'entrée n'est pas incluse dans cette liste. Les zéros initiaux servent à créer les feuilles du graphe et ne constituent pas un sample supplémentaire entraîné automatiquement.

La stratégie `SGD` exige un taux d'apprentissage à sa construction. La configuration passée à `Trainer` est ensuite appliquée par `Optimizer` et prend le dessus si les deux valeurs diffèrent. L'exemple fournit la même valeur aux deux endroits.

### API principale du réseau

| Appel | Comportement |
| --- | --- |
| `network.setInputs(begin, end)` | Modifie les feuilles d'entrée existantes à partir d'une plage de `std::vector<double>::const_iterator`. |
| `network.predict()` | Recalcule le graphe et retourne les sorties dans un `std::vector<double>`. |
| `network.getOutputs()` | Retourne une référence constante aux handles des sorties. |
| `network.parameters()` | Retourne les handles des poids et biais. Copier ces handles ne duplique pas les paramètres. |
| `network.getInputSize()` / `network.getOutputSize()` | Retourne les dimensions d'entrée et de sortie. |
| `network.getDepth()` | Retourne le nombre de couches calculatoires. |

L'ancienne forme `setInputs(values)` n'appartient plus à l'API actuelle. Les valeurs des sorties ne sont pas recalculées par `setInputs()` seul : appeler `predict()` ou un forward avant de les lire.

## Données et entraînement

Pour `N` samples de dimension d'entrée `d_in` et de sortie `d_out`, les longueurs attendues sont `N * d_in` pour `inputs` et `N * d_out` pour `expected`. Les valeurs d'un même sample sont consécutives dans chaque vecteur, et les samples suivent le même ordre dans les deux listes.

La taille d'un batch est un **nombre de samples**. Par exemple, avec neuf samples et une taille de batch de quatre, le trainer traite des groupes de `4`, `4`, puis `1` sample.

Un appel à `Trainer::train()` effectue **un passage sur le dataset**, sans mélange préalable. Pour effectuer plusieurs epochs, réutiliser le même réseau et le même trainer et répéter cet appel. La méthode retourne actuellement `void` ; elle ne fournit pas d'historique de loss.

La MSE moyenne l'erreur sur les sorties d'un sample. Le trainer accumule ensuite les gradients des samples du batch et fournit à SGD le coefficient `1.0 / nombre_reel_de_samples`. Les poids sont mis à jour une fois par batch.

Pour le détail des signatures, du format des données et de la gestion des gradients, consulter le [README de training](training/README.md).

## Tests

### Tests du moteur

Les dix scénarios existants de MicroGrad peuvent être construits indépendamment des modules de plus haut niveau :

```sh
cmake -S . -B build-core-tests -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=OFF -DTRAINING_BUILD=OFF -DNETWORKMANAGER_BUILD=OFF -DBUILD_TESTING=ON
cmake --build build-core-tests --config Debug
ctest --test-dir build-core-tests -C Debug --output-on-failure
```

Ils couvrent les opérations, les dépendances partagées, le recalcul du graphe, l'accumulation des gradients, plusieurs losses, la sélection de la cible et la comparaison à des différences finies. Chaque scénario est exécuté dans un processus distinct, car le graphe est global.

Pour construire également la démonstration du moteur, ajouter `-DMICROGRAD_BUILD_EXAMPLE=ON` à la configuration.

### Tests du réseau

> `neural/test/test.cpp` contient encore des appels à `setInputs()` avec un seul argument. Ces appels doivent être adaptés à l'interface par itérateurs avant de compiler les tests du réseau.

Après cette adaptation, les deux scénarios existants se lancent ainsi :

```sh
cmake -S . -B build-neural-tests -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=ON -DTRAINING_BUILD=OFF -DNETWORKMANAGER_BUILD=OFF -DBUILD_TESTING=ON
cmake --build build-neural-tests --config Debug
ctest --test-dir build-neural-tests -C Debug --output-on-failure
```

Cette configuration enregistre les dix tests du moteur et les deux tests `neural_prediction` et `neural_validation`. Un filtre `-R "^neural_"` permet de ne lancer que ces derniers après compilation.

Aucun fichier de tests dédié à `training` ou `networkmanager` n'est encore fourni dans le dépôt. Des scénarios utiles à ajouter sont les batchs complets et incomplets, le rejet des datasets invalides avant modification des poids et la comparaison des mises à jour à un calcul de référence.

## Contrats et limites actuelles

> Dans la dernière archive source vérifiée, `networkmanager/include/NetworkManager.hpp` contient une accolade fermante supplémentaire après le namespace `ML`. Si elle est encore présente dans votre version locale, la retirer avant de compiler le gestionnaire. CMake ne modifie pas les sources C++.

- **Même réseau pendant toute la session.** La loss du trainer est construite avec les sorties du réseau passé à son constructeur. Les appels directs à `Trainer::train()` doivent utiliser ce même réseau. Le `NetworkManager` garantit cette association dans sa propre interface.
- **Validation préalable des samples à compléter.** Le contrôle global compare actuellement les rapports de tailles ; la divisibilité par les dimensions est vérifiée dans chaque batch. Des listes représentant le même nombre fractionnaire de samples peuvent ainsi être rejetées après une première mise à jour. Fournir des listes composées exclusivement de samples complets et de nombres de samples identiques.
- **Graphe global.** Plusieurs réseaux partagent `GraphManager`. `clearAllGrad()` et `Optimizer::zeroGrad()` affectent tous ses nœuds. `clearAll()` remet les données et gradients à zéro, y compris les paramètres, sans supprimer la topologie.
- **Réutilisation du graphe.** Reconstruire le réseau, la loss ou les connexions ajoute de nouveaux nœuds. Un nouveau sample se traite en modifiant les feuilles existantes.
- **Copies et résultats.** `NetworkManager::train()` et `Trainer::train()` reçoivent actuellement les deux vecteurs de données par valeur, ce qui peut occasionner deux copies supplémentaires. Ces méthodes ne retournent ni métrique ni historique. Les poids sont initialisés aléatoirement, sans option de seed exposée par `Network`.
- **Fonctionnalités disponibles.** Seules MSE et SGD sont implémentées dans `training`. Il n'y a actuellement ni mélange automatique des samples, ni chargement de fichiers de données intégré à la bibliothèque, ni sauvegarde de modèle. Le chargeur MNIST peut être utilisé séparément.

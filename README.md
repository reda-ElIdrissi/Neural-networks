# AI-MicroGrad

Projet éducatif en **C++17** consacré à la différentiation automatique et à l'entraînement de réseaux de neurones. Le moteur scalaire `micrograd` construit un graphe de calcul réutilisable ; `neural` y construit les neurones et les couches ; `training` fournit la fonction de perte, l'optimiseur et le parcours du dataset en mini-batchs.

Le réseau et sa loss sont construits une fois. Les exemples suivants modifient les feuilles d'entrée et les valeurs attendues, puis réutilisent les mêmes opérations pour les passes forward et backward. Le calcul utilise des `double` et la bibliothèque standard C++.

## Organisation

| Dossier | Contenu et rôle |
| --- | --- |
| [`micrograd/`](micrograd/README.md) | `Value`, `GraphManager`, opérations scalaires, activations et rétropropagation. |
| [`neural/`](neural/include/network.hpp) | `Neurone`, `Layer`, `Network` et activation configurable par couche. |
| [`training/`](training/README.md) | `Loss` avec MSE, `Optimizer` avec SGD et `Trainer` pour l'apprentissage par mini-batchs. |

| Fichier | Rôle |
| --- | --- |
| `CMakeLists.txt` | Configuration du projet et des bibliothèques `micrograd` et `training`. |
| `neural/CMakeLists.txt` | Configuration de la bibliothèque `neural`, appelée depuis la racine. |
| `micrograd/tests/test.cpp` | Dix scénarios de test du moteur. |
| `neural/test/test.cpp` | Deux scénarios de test du réseau ; adaptation à l'API par itérateurs encore nécessaire. |
| `training/include/` | Interfaces publiques `loss.hpp`, `optimizer.hpp` et `trainer.hpp`. |
| `training/src/` | Implémentations de la loss, de l'optimiseur et de la boucle d'entraînement. |

Les classes du moteur appartiennent à `MICROGRAD`, celles du réseau à `NEURAL`, et les classes de perte, d'optimisation et d'entraînement à **`TRAINING`**. Les anciens dossiers séparés `loss/` et `optimizer/` ne sont plus utilisés.

## Fonctionnalités

- Opérations scalaires `+`, `-`, `*` et `/`, avec différentiation automatique en mode inverse.
- Activations `tanh` et GeLU exacte ; une activation par couche, couche de sortie comprise.
- Réseaux entièrement connectés, collecte des poids et des biais et réutilisation des entrées du graphe.
- MSE moyennée sur les coordonnées de sortie d'un sample.
- SGD configurable, avec coefficient de normalisation appliqué aux gradients.
- Données d'entrée et cibles dans deux vecteurs plats.
- Accumulation des gradients dans un batch, puis une mise à jour normalisée par son nombre réel de samples.
- Traitement du dernier batch incomplet, sans création d'un nouveau graphe pour chaque sample.

## Compiler

### Prérequis et état des sources

- CMake **3.20 ou supérieur**.
- Un compilateur compatible **C++17**, par exemple GCC, Clang ou MSVC.
- Un outil de build compatible avec le générateur choisi : Make, Ninja ou les outils Visual Studio.

> Dans l'état actuel des sources, le constructeur d'`Optimizer` dans `training/include/optimizer.hpp` doit encore recevoir un point-virgule après l'appel à `setConfig(_config)`. Cette erreur C++ bloque la compilation de `training` ; elle ne vient pas de la configuration CMake. Les compilations du moteur seul et du réseau sans `training` restent disponibles.

Toutes les commandes suivantes sont à exécuter depuis la racine du dépôt. Utiliser de préférence un nouveau répertoire de build lors du passage à cette organisation.

### Projet complet

Après correction de la syntaxe indiquée ci-dessus :

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=ON
cmake --build build --config Release
```

La configuration construit trois bibliothèques statiques :

| Cible | Sources | Dépendance publique |
| --- | --- | --- |
| `micrograd` | `micrograd/src/value.cpp`, `graphmanager.cpp`, `normal.cpp` | Bibliothèque standard C++. |
| `neural` | `neural/src/neurone.cpp`, `layer.cpp`, `network.cpp` | `micrograd`. |
| `training` | `training/src/loss.cpp`, `optimizer.cpp`, `trainer.cpp` | `neural`, puis `micrograd` par transitivité. |

`main.cpp` et les fichiers de tests ne font pas partie de ces bibliothèques.

### Moteur seul

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=OFF -DTRAINING_BUILD=OFF
cmake --build build-core --config Release
```

### Réseau sans entraînement

```sh
cmake -S . -B build-neural -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=OFF
cmake --build build-neural --config Release
```

### Options CMake

| Option | Valeur initiale | Effet |
| --- | --- | --- |
| `NEURAL_BUILD` | `ON` | Construit la bibliothèque `neural`. |
| `TRAINING_BUILD` | Valeur de `NEURAL_BUILD` lors de la première configuration | Construit la bibliothèque `training`. Nécessite `NEURAL_BUILD=ON`. |
| `BUILD_TESTING` | `OFF` | Construit et enregistre les tests existants des modules activés. |
| `MICROGRAD_BUILD_EXAMPLE` | `OFF` | Construit la démonstration `micrograd_demo`. |

Les anciennes options `LOSS_BUILD` et `OPTIMIZER_BUILD`, ainsi que les anciennes cibles `loss` et `optimizer`, sont remplacées par **`TRAINING_BUILD` et `training`**. La loss et l'optimiseur restent des classes distinctes, mais appartiennent désormais à la même bibliothèque de compilation que le trainer.

CMake conserve les options dans son cache. Désactiver `NEURAL_BUILD` ne réécrit pas une valeur `TRAINING_BUILD` déjà enregistrée : préciser les deux options pour passer au moteur seul. Une combinaison `TRAINING_BUILD=ON` et `NEURAL_BUILD=OFF` est rejetée à la configuration.

Avec Make ou Ninja, `CMAKE_BUILD_TYPE` sélectionne la configuration. Avec Visual Studio ou un autre générateur multi-configuration, la sélection se fait avec `--config Release` ou `--config Debug` lors du build, puis `-C` avec CTest.

## Utiliser les bibliothèques dans une application

Dans le CMake de l'application, intégrer le dépôt comme sous-projet puis lier la cible nécessaire :

```cmake
add_subdirectory(chemin/vers/AI-MicroGrad ai-micrograd-build)
add_executable(mon_application main.cpp)
target_link_libraries(mon_application PRIVATE training)
```

Adapter le chemin au dépôt. La cible `training` transmet les dépendances vers `neural` et `micrograd`, les chemins d'inclusion publics et l'exigence C++17. Il n'est pas nécessaire de recopier les sources des bibliothèques dans l'exécutable.

Pour une application de prédiction seulement, lier `neural`. Pour utiliser uniquement le moteur scalaire, lier `micrograd`. Les headers du moteur sont alors accessibles avec `value.hpp` et `graphmanager.hpp`.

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
cmake -S . -B build-core-tests -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=OFF -DTRAINING_BUILD=OFF -DBUILD_TESTING=ON
cmake --build build-core-tests --config Debug
ctest --test-dir build-core-tests -C Debug --output-on-failure
```

Ils couvrent les opérations, les dépendances partagées, le recalcul du graphe, l'accumulation des gradients, plusieurs losses, la sélection de la cible et la comparaison à des différences finies. Chaque scénario est exécuté dans un processus distinct, car le graphe est global.

Pour construire également la démonstration du moteur, ajouter `-DMICROGRAD_BUILD_EXAMPLE=ON` à la configuration.

### Tests du réseau

> `neural/test/test.cpp` contient encore des appels à `setInputs()` avec un seul argument. Ces appels doivent être adaptés à l'interface par itérateurs avant de compiler les tests du réseau.

Après cette adaptation, les deux scénarios existants se lancent ainsi :

```sh
cmake -S . -B build-neural-tests -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=ON -DTRAINING_BUILD=OFF -DBUILD_TESTING=ON
cmake --build build-neural-tests --config Debug
ctest --test-dir build-neural-tests -C Debug --output-on-failure
```

Cette configuration enregistre les dix tests du moteur et les deux tests `neural_prediction` et `neural_validation`. Un filtre `-R "^neural_"` permet de ne lancer que ces derniers après compilation.

Aucun fichier de tests dédié à `training` n'est encore fourni dans le dépôt ; le CMake n'en invente pas. Des scénarios utiles à ajouter sont les batchs complets et incomplets, le rejet des datasets invalides avant modification des poids et la comparaison des mises à jour à un calcul de référence.

## Contrats et limites actuelles

- **Même réseau pendant toute la session.** La loss du trainer est construite avec les sorties du réseau passé à son constructeur. Les appels à `train()` doivent utiliser ce même réseau.
- **Validation préalable des samples à compléter.** Le contrôle global compare actuellement les rapports de tailles ; la divisibilité par les dimensions est vérifiée dans chaque batch. Des listes représentant le même nombre fractionnaire de samples peuvent ainsi être rejetées après une première mise à jour. Fournir des listes composées exclusivement de samples complets et de nombres de samples identiques.
- **Graphe global.** Plusieurs réseaux partagent `GraphManager`. `clearAllGrad()` et `Optimizer::zeroGrad()` affectent tous ses nœuds. `clearAll()` remet les données et gradients à zéro, y compris les paramètres, sans supprimer la topologie.
- **Réutilisation du graphe.** Reconstruire le réseau, la loss ou les connexions ajoute de nouveaux nœuds. Un nouveau sample se traite en modifiant les feuilles existantes.
- **Copies et résultats.** `train()` reçoit actuellement les deux vecteurs de données par valeur. Il ne retourne ni métrique ni historique. Les poids sont initialisés aléatoirement, sans option de seed exposée par `Network`.
- **Fonctionnalités disponibles.** Seules MSE et SGD sont implémentées dans `training`. Il n'y a actuellement ni mélange automatique des samples, ni chargement de fichiers de données, ni sauvegarde de modèle, ni `NetworkManager`.

Un gestionnaire de session pourra ensuite simplifier l'assemblage du réseau et du trainer, l'enchaînement des epochs et l'accès à la prédiction, en réutilisant les responsabilités déjà présentes.

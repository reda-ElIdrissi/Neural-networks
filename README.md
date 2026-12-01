# AI-MicroGrad

Ce projet C++17 relie deux niveaux de calcul. Le moteur `micrograd` enregistre des opérations sur des scalaires et calcule leurs dérivées par rétropropagation. La bibliothèque `neural` utilise ces mêmes opérations pour construire des réseaux de neurones entièrement connectés et recalculer leurs prédictions quand les entrées changent.

| Module | Pour commencer |
| --- | --- |
| [MicroGrad](micrograd/README.md) | Construire une expression avec `Value`, choisir une sortie à différencier et lire les gradients. |
| [Neural](neural/README.md) | Assembler des couches, choisir une activation `tanh` ou GeLU pour chacune, prédire et mettre à jour les paramètres. |

## Compiler le projet

Installer CMake 3.20 ou supérieur et un compilateur compatible C++17. Depuis la racine du dépôt, ces commandes construisent les deux bibliothèques statiques en mode Release.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Pour **compiler uniquement MicroGrad**, désactiver le module réseau dans un répertoire de compilation distinct.

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=OFF
cmake --build build-core --config Release
```

| Option CMake | Par défaut | Effet |
| --- | --- | --- |
| `NEURAL_BUILD` | `ON` | Ajoute la bibliothèque `neural`, qui dépend de `micrograd`. |
| `BUILD_TESTING` | `OFF` | Compile et enregistre les tests des modules activés. |
| `MICROGRAD_BUILD_EXAMPLE` | `OFF` | Construit `micrograd_demo`, un exemple de calcul de gradients. |

Dans une application CMake qui inclut le projet, utiliser `target_link_libraries(mon_application PRIVATE micrograd)` pour le moteur seul ou `target_link_libraries(mon_application PRIVATE neural)` pour le réseau. La cible `neural` transmet la dépendance vers `micrograd`.

## Exécuter les tests

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DBUILD_TESTING=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Les [tests du moteur](micrograd/tests/test.cpp) vérifient les opérations, le recalcul du graphe, la sélection de la cible et l’accumulation des gradients. Les [tests système du réseau](neural/test/test.cpp) fixent les poids et les biais pour obtenir des résultats reproductibles.

| Scénario du réseau | Vérification |
| --- | --- |
| `neural_prediction` | Compare les deux sorties d’un réseau tanh → GeLU à un calcul de référence et vérifie que les mêmes nœuds de sortie sont utilisés après un changement des entrées. |
| `neural_validation` | Vérifie le rejet des dimensions et nombres d’activations invalides, ainsi que la conservation des entrées après une mise à jour rejetée. |

Pour exécuter les deux scénarios du réseau, utiliser `ctest --test-dir build -C Release -R "^neural_" --output-on-failure`. Avec `NEURAL_BUILD=OFF` et `BUILD_TESTING=ON`, CTest exécute uniquement les tests du moteur.

# AI-MicroGrad

Ce projet éducatif en C++17 construit progressivement les primitives nécessaires à l’entraînement d’un réseau de neurones. Le moteur `micrograd` enregistre des opérations scalaires dans un graphe computationnel réutilisable et calcule leurs dérivées par rétropropagation. La bibliothèque `neural` construit des réseaux entièrement connectés à partir de ces opérations. Les modules `loss` et `optimizer` permettent de mesurer l’erreur des prédictions et de mettre à jour les paramètres entraînables.

Le graphe est construit une fois, puis recalculé lorsque les entrées, les valeurs attendues ou les paramètres changent. Les passes forward et backward restent contrôlées explicitement par l’utilisateur. Le projet ne dépend que de la bibliothèque standard C++.

## Modules

| Module | Responsabilité |
| --- | --- |
| [MicroGrad](micrograd/README.md) | Opérations `+`, `-`, `*`, `/`, activations `tanh` et GeLU exacte, recalcul du graphe, rétropropagation et accumulation sélective des gradients. |
| [Neural](neural/README.md) | Construction de neurones et de couches entièrement connectées, activation configurable par couche, prédiction et collecte des poids et biais. |
| [Loss](loss/include/loss.hpp) | Construction d’une fonction de perte dans le graphe. La stratégie disponible est MSE (*Mean Squared Error*). |
| [Optimizer](optimizer/include/optimizer.hpp) | Mise à jour des paramètres à partir de leurs gradients. La stratégie disponible est SGD, avec un taux d’apprentissage configurable. |

```text
AI-MicroGrad/
├── CMakeLists.txt
├── README.md
├── micrograd/
│   ├── include/          # Value, GraphManager, nœuds et stratégies
│   ├── src/              # Moteur, loi normale et démonstration
│   ├── tests/test.cpp
│   └── README.md
├── neural/
│   ├── CMakeLists.txt
│   ├── include/          # Neurone, Layer, Network, activations
│   ├── src/
│   ├── test/test.cpp
│   └── README.md
├── loss/
│   ├── include/loss.hpp
│   └── src/loss.cpp
└── optimizer/
    ├── include/optimizer.hpp
    └── src/optimizer.cpp
```

`neural`, `loss` et `optimizer` dépendent chacun de `micrograd`, mais ne dépendent pas les uns des autres. Ils partagent les objets `MICROGRAD::Value`, qui contiennent les identifiants des nœuds du graphe global. Copier un `Value` ne duplique pas le nœud ni ses données.

## Compiler le projet

Installer CMake 3.20 ou supérieur et un compilateur compatible C++17 (GCC, Clang ou MSVC). Depuis la racine du dépôt, ces commandes construisent les quatre bibliothèques statiques en mode Release.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Pour **compiler uniquement MicroGrad**, utiliser un répertoire de compilation distinct et désactiver les trois modules de plus haut niveau.

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=OFF -DLOSS_BUILD=OFF -DOPTIMIZER_BUILD=OFF
cmake --build build-core --config Release
```

| Option CMake | Par défaut | Effet |
| --- | --- | --- |
| `NEURAL_BUILD` | `ON` | Ajoute la bibliothèque `neural`. |
| `LOSS_BUILD` | Valeur initiale de `NEURAL_BUILD` | Ajoute la bibliothèque `loss`. |
| `OPTIMIZER_BUILD` | Valeur initiale de `NEURAL_BUILD` | Ajoute la bibliothèque `optimizer`. |
| `BUILD_TESTING` | `OFF` | Compile et enregistre les tests existants du moteur et, si activé, du réseau. |
| `MICROGRAD_BUILD_EXAMPLE` | `OFF` | Construit `micrograd_demo`, un exemple de calcul de gradients. |

Les options `LOSS_BUILD` et `OPTIMIZER_BUILD` peuvent être activées indépendamment de `NEURAL_BUILD`. Sur une configuration neuve, `-DNEURAL_BUILD=OFF` suffit à désactiver les trois modules. CMake conserve cependant les options dans son cache : dans un dossier déjà configuré, préciser les trois options pour une compilation du moteur seul.

### Utiliser les bibliothèques dans une application CMake

Après avoir intégré le projet avec `add_subdirectory`, lier l’application aux cibles nécessaires :

```cmake
target_link_libraries(mon_application PRIVATE neural loss optimizer)
```

Les trois cibles transmettent automatiquement leur dépendance vers `micrograd`. Pour utiliser uniquement le moteur, lier l’application à `micrograd`.

Les headers des modules sont accessibles, entre autres, via `neural/include/network.hpp`, `loss/include/loss.hpp` et `optimizer/include/optimizer.hpp` en liant les cibles correspondantes. Avec le moteur seul, les headers `value.hpp` et `graphmanager.hpp` sont directement accessibles.

## Utilisation des modules

### Réseau neuronal

`NEURAL::Network` reçoit les tailles des couches calculatoires, les valeurs initiales des entrées et une activation par couche, y compris la couche de sortie. Le nombre d’entrées est déduit du deuxième argument. Les activations disponibles sont `NEURAL::tanhActivFunc{}` et `NEURAL::GeLUActivFunc{}`.

| Appel | Effet |
| --- | --- |
| `network.setInputs(values)` | Modifie les feuilles d’entrée existantes. |
| `network.predict()` | Recalcule le graphe et retourne un `std::vector<double>`. |
| `network.getOutputs()` | Retourne les handles `Value` des sorties, nécessaires à la construction de la loss. |
| `network.parameters()` | Retourne les handles des poids et biais, dans l’ordre des couches puis des neurones. |

Pour les détails de construction et un exemple de prédiction, consulter la [documentation Neural](neural/README.md).

### Fonction de perte (MSE)

Le namespace `LOSS_FUNCTION` expose la stratégie `MSE`, le type `LossFunction` (un `std::variant`) et la classe `Loss`. Cette dernière construit le graphe de la loss à partir d’une stratégie et de deux vecteurs de `Value` : les prédictions et les valeurs attendues.

La MSE est la moyenne des carrés des écarts entre les sorties et les valeurs attendues :

$$
\mathrm{MSE}=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

Ici, `n` est le nombre de sorties pour un exemple, non le nombre d’exemples du batch. Les deux vecteurs doivent être non vides et de même taille ; sinon la stratégie déclenche `std::invalid_argument`.

`Loss::getOutput()` retourne le `Value` scalaire représentant la loss. Conserver ce handle dans une variable pour le transmettre à `GraphManager::setTarget()`, qui attend actuellement une référence non constante. Pour traiter de nouveaux exemples sans reconstruire la loss, modifier les données des feuilles correspondant aux valeurs attendues, puis recalculer le graphe.

### Optimiseur (SGD)

Le namespace `OPTIMIZER` expose `SGD`, `SgdConfig`, `OptimizerStrategy`, `OptimizerConfig` et `Optimizer`. La stratégie SGD utilise le gradient déjà calculé par MicroGrad pour mettre à jour chaque paramètre :

$$
\theta \leftarrow \theta - \eta\frac{\partial L}{\partial\theta}
$$

`η` désigne le taux d’apprentissage. La mise à jour modifie les données des nœuds existants ; elle n’ajoute aucune opération au graphe.

| Appel | Effet |
| --- | --- |
| `OPTIMIZER::SGD(learning_rate)` | Configure la stratégie de descente de gradient. |
| `Optimizer::step(parameters)` | Met à jour les paramètres transmis à partir de leurs gradients. |
| `Optimizer::zeroGrad()` | Réinitialise tous les gradients du graphe global. |
| `Optimizer::setConfig(OPTIMIZER::SgdConfig{learning_rate})` | Modifie le taux d’apprentissage de la stratégie active. |

Les variantes de stratégie et de configuration permettent d’étendre l’optimiseur ultérieurement. Seul SGD est implémenté pour l’instant. Il ne valide pas encore les valeurs du taux d’apprentissage et n’effectue pas de normalisation automatique par taille de batch.

## Principe de l’entraînement

```text
Entrées -> Network -> Prédictions -> Loss <- Valeurs attendues
                                      |
                               Backpropagation
                                      |
                                Gradients
                                      |
                                 Optimizer
                                      |
                             Poids et biais actualisés
```

La construction du réseau, des feuilles représentant les valeurs attendues et de la loss est distincte de l’entraînement. Pour chaque exemple, les données changent, le graphe est recalculé et les gradients sont propagés depuis la loss. Pour accumuler les gradients sur plusieurs exemples, les poids et biais sont déjà marqués avec `keepGrad(true)` par `Neurone`. La méthode `clearNonPersistentGad()` de `GraphManager` réinitialise les gradients intermédiaires sans effacer ceux des paramètres persistants.

Lors d’un mini-batch, les gradients persistants représentent la somme des contributions des exemples. Si l’objectif est de minimiser la moyenne des pertes du batch, la boucle d’entraînement devra prendre en compte le nombre réel d’exemples avant la mise à jour. `Optimizer::step()` ne le fait pas automatiquement. Les gradients et les prédictions doivent être actualisés aux moments appropriés : une mise à jour des paramètres ne déclenche pas à elle seule un nouveau `forward()`.

Le projet ne fournit pas encore de boucle d’entraînement complète, de gestionnaire de dataset ni d’optimiseur avancé.

## Exécuter les tests

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DLOSS_BUILD=ON -DOPTIMIZER_BUILD=ON -DBUILD_TESTING=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Les dix [tests du moteur](micrograd/tests/test.cpp) vérifient les opérations arithmétiques, le recalcul du graphe, la sélection de la cible, les gradients numériques et l’accumulation des gradients. Les deux [tests système du réseau](neural/test/test.cpp) fixent les poids et les biais pour obtenir des résultats reproductibles.

| Scénario du réseau | Vérification |
| --- | --- |
| `neural_prediction` | Compare les deux sorties d’un réseau tanh → GeLU à un calcul de référence et vérifie la réutilisation des nœuds de sortie après un changement d’entrée. |
| `neural_validation` | Vérifie le rejet des dimensions et nombres d’activations invalides, ainsi que la conservation des entrées après une mise à jour rejetée. |

Pour exécuter les deux scénarios du réseau :

```sh
ctest --test-dir build -C Release -R "^neural_" --output-on-failure
```

Avec `NEURAL_BUILD=OFF` et `BUILD_TESTING=ON`, seuls les dix tests du moteur sont enregistrés. Les modules `loss` et `optimizer` n’ont pas encore de fichiers de tests dédiés dans le dépôt.

## Limites actuelles et prochaines étapes

- Le `GraphManager` est global : plusieurs réseaux partagent le même graphe. `clearAllGrad()` et `Optimizer::zeroGrad()` affectent tous ses nœuds.
- Le graphe conserve les nœuds ajoutés ; reconstruire le réseau ou appeler à nouveau `Layer::connect()` ajoute des opérations. Le rejet tardif d’une configuration invalide peut également laisser des nœuds inutilisés.
- La sélection des activations est limitée à Tanh et GeLU, y compris en sortie ; une activation identité pourra être ajoutée pour la régression.
- La suite consiste à intégrer des tests dédiés aux activations, à la MSE et à SGD, puis à développer la boucle d’entraînement et la gestion des mini-batchs. XOR constitue un premier cas de validation de bout en bout.

# NetworkManager

Le module `networkmanager` fournit l'interface de haut niveau du projet AI-MicroGrad. La classe `ML::NetworkManager` regroupe un réseau entièrement connecté et son trainer pour entraîner puis utiliser le même modèle, sans manipuler directement le graphe de calcul.

## Architecture

```text
ML::NetworkManager
├── NEURAL::Network model
└── TRAINING::Trainer trainer
    ├── TRAINING::Loss
    └── TRAINING::Optimizer
```

Le réseau est construit avant le trainer, dont la loss utilise les sorties du modèle. Le manager délègue les mini-batchs, la rétropropagation et les mises à jour au trainer. Il transmet les nouvelles entrées au réseau pour la prédiction. Le graphe scalaire reste géré par `MICROGRAD::GraphManager`.

| Fichier | Rôle |
| --- | --- |
| [`include/NetworkManager.hpp`](include/NetworkManager.hpp) | Interface publique et constructeur. |
| [`src/NetworkManager.cpp`](src/NetworkManager.cpp) | Implémentation de `train()` et `predict()`. |

Pour les opérations internes, consulter les README de [MicroGrad](../micrograd/README.md) et de [training](../training/README.md).

## Compilation

La cible `networkmanager` est une bibliothèque statique définie dans le [CMakeLists.txt racine](../CMakeLists.txt). Elle dépend publiquement de `training`, qui dépend de `neural` et de `micrograd`.

Depuis la racine du projet :

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=ON -DNETWORKMANAGER_BUILD=ON
cmake --build build --config Release --target networkmanager
```

Prérequis : CMake 3.20 ou supérieur et un compilateur C++17.

Pour intégrer la bibliothèque dans une application CMake :

```cmake
add_subdirectory(chemin/vers/AI-MicroGrad ai-micrograd-build)
add_executable(mon_application main.cpp)
target_link_libraries(mon_application PRIVATE networkmanager)
```

L'inclusion `#include "NetworkManager.hpp"` est alors disponible, ainsi que les dépendances transitives. Pour compiler directement un `main.cpp` placé à la racine du dépôt, utiliser l'option `NETWORKMANAGER_BUILD_APP=ON` (voir le [README global](../README.md)).

## API publique

### Constructeur

```cpp
NetworkManager(
    std::vector<unsigned long> layer_sizes,
    std::vector<double> _inputs,
    std::vector<NEURAL::Activation> activations,
    TRAINING::OptimizerStrategy _strat,
    TRAINING::LossFunction _loss,
    TRAINING::OptimizerConfig _config
);
```

| Paramètre | Signification |
| --- | --- |
| `layer_sizes` | Nombre de neurones dans chaque couche calculatoire, sortie comprise. La couche d'entrée n'est pas incluse. |
| `_inputs` | Valeurs initiales des entrées. Leur nombre fixe la dimension d'entrée. Des zéros suffisent pour construire le graphe. |
| `activations` | Une activation par couche : `NEURAL::tanhActivFunc{}` ou `NEURAL::GeLUActivFunc{}`. |
| `_strat` | Stratégie de l'optimiseur, actuellement `TRAINING::SGD{learning_rate}`. |
| `_loss` | Stratégie de loss, actuellement `TRAINING::MSE{}`. |
| `_config` | Configuration de l'optimiseur, actuellement `TRAINING::SgdConfig{learning_rate}`. |

Le taux d'apprentissage fourni par la configuration est appliqué après la construction de la stratégie SGD. Utiliser la même valeur dans les deux arguments pour éviter toute ambiguïté.

### Entraînement

```cpp
void train(
    std::vector<double>& inputs,
    std::vector<double> expected,
    unsigned long batch_size = 4,
    unsigned long epoch = 15
);
```

Chaque epoch parcourt le dataset dans son ordre initial. Les poids et les biais sont mis à jour une fois par batch. Si le dernier batch est incomplet, le coefficient de normalisation tient compte de son nombre réel de samples.

Les entrées et les cibles sont des vecteurs plats. Pour `N` samples, `d_in` entrées et `d_out` sorties, les tailles attendues sont :

- `inputs.size() == N * d_in` ;
- `expected.size() == N * d_out`.

Les valeurs d'un sample sont consécutives, et l'ordre des samples est identique dans les deux vecteurs. `batch_size` compte des samples, pas des valeurs scalaires. Fournir uniquement des samples complets et un batch de taille strictement positive.

### Entraînement conjoint avec CombinedTraining

Dans cet exemple, l'autoencodeur reconstruit chaque entrée. Un second réseau utilise sa couche latente pour prédire une cible scalaire. Le trainer du premier manager effectue une seule rétropropagation par échantillon à partir de la somme des deux pertes.

```cpp
#include "AutoEncoder.hpp"
#include "combinedtraining.hpp"
#include <vector>

int main() {
    const NEURAL::Shape shape{1, 1, 1};
    const NEURAL::DenseSpec layer{1, NEURAL::tanhActivFunc{}};
    ML::AutoEncoder ae(0, {0.0}, shape, layer, layer);
    ML::NetworkManager head("head", shape, ae.getLatentLayerOutput(),
        TRAINING::SGD{0.01}, TRAINING::MSE{}, TRAINING::SgdConfig{0.01}, layer);
    ML::CombinedTraining combined(&ae, &head);

    const std::vector<double> inputs{0.1, 0.5, 0.9};
    const std::vector<double> labels{-1, 0, 1};
    combined.train(inputs, inputs, {labels.cbegin(), labels.cend()}, {1}, 2, 2, {
        [&](double coeff) { ae.optimize(coeff); },
        [&](double coeff) { head.optimize(coeff); }
    });
}
```

Le deuxième argument contient les cibles du manager 0. Pour chaque manager suivant, fournir une paire d'itérateurs `[début, fin)` et une largeur de sortie, dans l'ordre des managers. Tous les jeux de données doivent contenir le même nombre d'échantillons.

Le dernier argument contient un callback par manager, y compris le premier. À la fin de chaque batch, le trainer les appelle dans l'ordre avec le coefficient `1.0 / nombre_effectif`. Ici, chaque epoch produit deux appels par manager avec les coefficients `0.5` puis `1.0`.

`CombinedTraining` conserve des pointeurs non propriétaires. Garder les managers à la même adresse et conserver leurs connexions au graphe pendant toute son utilisation. Les vecteurs de cibles et leurs itérateurs doivent rester valides pendant `train()`.

### Prédiction

```cpp
std::vector<double> predict(std::vector<double> inputs);
```

L'argument contient les entrées d'un seul sample et doit avoir la dimension fixée à la construction. Le manager actualise les feuilles d'entrée du graphe, puis demande au réseau de recalculer ses sorties. Le résultat contient une valeur par neurone de sortie. Cette opération ne met pas à jour les paramètres.

## Exemple minimal

Le réseau suivant possède deux entrées, trois neurones cachés et une sortie. Il effectue dix passages sur quatre exemples du problème XOR, avec des cibles `-1` et `+1`.

```cpp
#include "NetworkManager.hpp"
#include <iostream>
#include <vector>

int main() {
    const double learning_rate = 0.05;

    ML::NetworkManager manager(
        {3, 1},
        {0.0, 0.0},
        {NEURAL::tanhActivFunc{}, NEURAL::tanhActivFunc{}},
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

    for (int epoch = 0; epoch < 10; ++epoch) {
        manager.train(inputs, expected, 2);
    }

    const auto prediction = manager.predict({0.0, 1.0});
    std::cout << prediction.front() << '\n';
}
```

Cet exemple illustre l'API ; dix epochs ne garantissent pas la convergence. Le manager doit rester en dehors de la boucle des epochs pour conserver les paramètres appris.

## Application à MNIST

Le manager peut piloter un MLP à 784 entrées (une image de 28 × 28 pixels) et 10 sorties (les chiffres de 0 à 9). Une configuration de départ possible utilise 32 neurones cachés avec GeLU, une sortie Tanh, MSE et SGD. Les scores de sortie ne sont pas des probabilités.

Le module ne lit pas lui-même les fichiers IDX. Le chargeur externe `mnist_loader.hpp`, s'il est disponible, fournit les vecteurs plats de pixels normalisés et de cibles one-hot compatibles avec `train()`.

Exemple d'intégration dans un `main.cpp` :

```cpp
#include "NetworkManager.hpp"
#include "mnist_loader.hpp"
#include <algorithm>
#include <iostream>
#include <iterator>
#include <vector>

int main() {
    auto train = MNIST::load(
        "data/mnist/train-images-idx3-ubyte",
        "data/mnist/train-labels-idx1-ubyte", 1000
    );
    auto test = MNIST::load(
        "data/mnist/t10k-images-idx3-ubyte",
        "data/mnist/t10k-labels-idx1-ubyte", 200
    );

    const double lr = 0.01;
    ML::NetworkManager manager(
        {32, 10}, std::vector<double>(784, 0.0),
        {NEURAL::GeLUActivFunc{}, NEURAL::tanhActivFunc{}},
        TRAINING::SGD{lr}, TRAINING::MSE{}, TRAINING::SgdConfig{lr}
    );

    for (int epoch = 0; epoch < 10; ++epoch) {
        manager.train(train.inputs, train.expected, 16);
        std::cout << "Epoch " << epoch + 1 << "/10\n";
    }

    std::size_t correct = 0;
    std::vector<int> predictions;
    for (std::size_t i = 0; i < test.size(); ++i) {
        const std::vector<double> image(
            test.inputs.cbegin() + i * 784,
            test.inputs.cbegin() + (i + 1) * 784
        );
        const auto scores = manager.predict(image);
        const auto digit = std::distance(
            scores.cbegin(), std::max_element(scores.cbegin(), scores.cend())
        );
        predictions.push_back(static_cast<int>(digit));
        if (digit == test.labels[i]) {
            ++correct;
        }
    }

    if (test.size() == 0) {
        std::cerr << "Empty test dataset\n";
        return 1;
    }
    std::cout << "Accuracy: " << 100.0 * correct / test.size() << "%\n";
    for (std::size_t i = 0; i < test.size(); ++i) {
        std::cout << "Predicted: " << predictions[i]
                  << " | Expected: " << static_cast<int>(test.labels[i])
                  << '\n';
    }
}
```

Placer le chargeur et le `main.cpp` à la racine, ainsi que les fichiers IDX décompressés dans `data/mnist/`. Compiler en mode Release :

```sh
cmake -S . -B build-app -DCMAKE_BUILD_TYPE=Release -DNETWORKMANAGER_BUILD_APP=ON
cmake --build build-app --config Release --target networkmanager_app
```

Exécuter depuis la racine du dépôt, avec `./build-app/networkmanager_app` sous Linux/WSL (Make ou Ninja), ou `.\build-app\Release\networkmanager_app.exe` sous Windows avec Visual Studio. La précision dépend des données, de l'initialisation et des hyperparamètres ; cet exemple ne garantit pas un résultat particulier.

Les fichiers `train-*` servent à apprendre et les fichiers `t10k-*` à évaluer. Ne pas transmettre ces derniers à `train()`. Pour comparer des hyperparamètres, réserver une partie des données d'entraînement à la validation.

## Contrats et limites

- Le manager conserve l'association entre le modèle et son trainer. Il ne faut pas reconstruire le manager entre les epochs.
- Le moteur utilise un graphe global : deux instances ne disposent pas de graphes indépendants et les opérations de remise à zéro des gradients sont globales.
- La surcharge d'entraînement conjoint lit les vecteurs par référence. Le trainer vérifie les dimensions et le nombre d'échantillons avant la première mise à jour.
- Seules MSE et SGD sont actuellement disponibles. `train()` ne retourne pas de métriques ni d'historique de loss. La prédiction fournit des scores numériques, et l'évaluation de la précision reste à la charge de l'application.
- Le manager ne fournit actuellement ni sauvegarde du modèle, ni chargement des poids, ni mélange automatique des samples. Le mini-batch accumule les gradients de calculs scalaires successifs ; il ne vectorise pas les opérations.

Les détails d'entraînement sont documentés dans [training/README.md](../training/README.md).

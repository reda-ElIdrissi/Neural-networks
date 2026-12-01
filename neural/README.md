# Neural

`neural` permet de construire un réseau de neurones entièrement connecté en C++17 et de calculer ses prédictions. Chaque couche applique une activation à la sortie de ses neurones. Le réseau relie les couches une fois dans le graphe de MicroGrad et réutilise ces connexions à chaque changement d’entrée. [Documentation du moteur MicroGrad](../micrograd/README.md)

## Architecture

| Composant | Rôle |
| --- | --- |
| [Neurone](include/neurone.hpp) | Calcule la somme pondérée de ses entrées et ajoute son biais. Pour `n` entrées, il possède `n` poids et un biais. |
| [Layer](include/layer.hpp) | Envoie le même vecteur d’entrées à chacun de ses neurones. Applique ensuite l’activation choisie à chaque résultat. |
| [Network](include/network.hpp) | Crée les entrées du graphe, construit les couches dans l’ordre et relie les sorties de chacune aux entrées de la suivante. |

Pour un neurone de poids `w`, de biais `b` et d’entrées `x`, le calcul se déroule en deux étapes.

```text
Neurone    z = b + w₁x₁ + … + wₙxₙ
Layer      y = activation(z)
```

`Network` reçoit une activation pour chaque couche, y compris la couche de sortie. Le type `NEURAL::Activation` est un `std::variant` qui accepte `tanhActivFunc{}` pour la tangente hyperbolique et `GeLUActivFunc{}` pour la GeLU exacte, définie par `x × Φ(x)`, où `Φ` est la fonction de répartition de la loi normale centrée réduite.

## Premier exemple

Le réseau suivant reçoit deux entrées, les transmet à trois neurones avec une activation `tanh`, puis produit une seule sortie avec une activation GeLU. Dans le constructeur, `{3, 1}` indique le nombre de neurones de chaque couche. Le nombre d’entrées est déduit du deuxième argument.

```cpp
#include <iostream>
#include "neural/include/network.hpp"

int main() {
    NEURAL::Network reseau(
        {3, 1},
        {0.5, -1.0},
        {NEURAL::tanhActivFunc{}, NEURAL::GeLUActivFunc{}}
    );

    std::cout << "Parametres : " << reseau.parameters().size() << '\n';
    std::cout << "Premiere prediction : " << reseau.predict().front() << '\n';

    reseau.setInputs({1.0, 0.25});
    std::cout << "Deuxieme prediction : " << reseau.predict().front() << '\n';
}
```

Le réseau compte **13 paramètres**. La première couche utilise trois fois deux poids et un biais, soit 9 paramètres. La dernière utilise trois poids et un biais, soit 4. Les prédictions varient d’une exécution à l’autre, car chaque neurone initialise ses paramètres par tirage uniforme dans `[-1, 1)`.

## Compilation avec CMake

Depuis la racine du dépôt, compiler la bibliothèque `neural` avec CMake 3.20 ou supérieur et un compilateur C++17. CMake construit aussi sa dépendance `micrograd`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON
cmake --build build --config Release --target neural
```

L’option `NEURAL_BUILD` est activée par défaut. Dans une application CMake qui inclut le dépôt, lier la cible de l’application à `neural` avec `target_link_libraries(mon_application PRIVATE neural)`. La dépendance vers MicroGrad est transmise à l’application.

### Exécuter le premier exemple avec GCC

Enregistrer le programme ci-dessus sous `exemple_neural.cpp` à la racine du dépôt, à côté des dossiers `micrograd/` et `neural/`. Compiler avec la commande suivante.

```sh
g++ -std=c++17 -I. -Imicrograd/include exemple_neural.cpp neural/src/neurone.cpp neural/src/layer.cpp neural/src/network.cpp micrograd/src/value.cpp micrograd/src/graphmanager.cpp micrograd/src/normal.cpp -o exemple_neural
```

Lancer `./exemple_neural` sous Linux ou macOS, ou `.\exemple_neural.exe` dans PowerShell sous Windows.

## Utilisation de l’API

| Appel | Effet |
| --- | --- |
| `reseau.getDepth()` | Retourne le nombre de couches, couche de sortie comprise. |
| `reseau.setInputs(valeurs)` | Écrit les nouvelles valeurs dans les nœuds d’entrée existants. |
| `reseau.predict()` | Lance un `forward()` sur le graphe global et retourne les sorties sous forme de `std::vector<double>`. |
| `reseau.getOutputs()` | Renvoie une référence constante au vecteur des `Value` de la dernière couche. Après un changement d’entrée, appeler `predict()` pour actualiser leurs valeurs. |
| `reseau.parameters()` | Retourne les paramètres dans l’ordre des couches, puis des neurones. Pour chaque neurone, les poids précèdent le biais. |

Le constructeur attend au moins une entrée, au moins une couche, des largeurs strictement positives et autant d’activations que de couches. Une dimension invalide déclenche `std::invalid_argument`. Les appels suivants à `setInputs()` doivent conserver le nombre d’entrées initial.

Le constructeur appelle `Layer::connect()` pour créer les opérations du graphe. Pour traiter un nouvel exemple, appeler `setInputs()` puis `predict()` suffit. Un nouvel appel à `connect()` construirait de nouvelles opérations.

## Tests du réseau

Le scénario `neural_prediction` vérifie les sorties du réseau pour des paramètres connus, puis après un changement d’entrée. Le scénario `neural_validation` vérifie le rejet des dimensions invalides et des listes d’activations incompatibles avec le nombre de couches. [Fichier des tests](test/test.cpp)

Pour compiler les tests du réseau et les exécuter avec CTest, lancer les commandes suivantes depuis la racine du dépôt.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DBUILD_TESTING=ON
cmake --build build --config Release --target neural_tests
ctest --test-dir build -C Release -R "^neural_" --output-on-failure
```

# AI-MicroGrad

Moteur de différentiation automatique scalaire (*autograd*) développé en C++17. Le projet vise à comprendre le fonctionnement de la rétropropagation et à construire progressivement les primitives nécessaires à l'entraînement d'un réseau de neurones.

Le moteur utilise un graphe de calcul réutilisable et une API de bas niveau : l'utilisateur contrôle explicitement les passes forward et backward, le choix de la sortie à différencier et l'accumulation des gradients.

## Fonctionnalités

- Opérations arithmétiques scalaires : addition, soustraction, multiplication et division.
- Construction automatique du graphe à partir des opérateurs C++ surchargés.
- Différentiation automatique en mode inverse (*reverse-mode automatic differentiation*).
- Recalcul complet ou partiel d'un graphe sans reconstruire ses opérations.
- Sélection de la sortie à différencier.
- Accumulation sélective des gradients des paramètres entre plusieurs exemples ou plusieurs fonctions de perte.
- Aucune dépendance externe : utilisation de la bibliothèque standard C++.

## Architecture

```text
AI-MicroGrad/
├── include/
│   ├── value.hpp
│   ├── graphmanager.hpp
│   └── nodes.hpp
├── src/
│   ├── value.cpp
│   ├── graphmanager.cpp
│   └── main.cpp          # Démonstration facultative
├── tests/
│   └── test.cpp          # Tests facultatifs
├── CMakeLists.txt
├── README.md
└── build/                # Généré par CMake (à ignorer dans Git)
```

| Composant | Rôle |
| --- | --- |
| `Value` | Handle léger contenant l'identifiant d'un nœud. Expose les opérations arithmétiques et l'accès aux données et gradients. |
| `ValueNode` | Stocke une valeur scalaire, son gradient, l'opération, les identifiants des opérandes et la stratégie de rétropropagation. |
| `GraphManager` | Singleton responsable de la création des nœuds, du stockage du graphe et de l'exécution des passes. |
| `*BackwardPropStrategy` | Stratégies de dérivation propres à chaque opération, regroupées dans un `std::variant`. |

Les nœuds sont stockés dans un `std::vector<ValueNode>`. Chaque opération ajoute un nouveau nœud après ses opérandes. Les identifiants constituent donc un ordre topologique naturel du graphe.

- **Forward :** parcours dans l'ordre croissant des identifiants pour recalculer les valeurs intermédiaires.
- **Backward :** parcours dans l'ordre décroissant à partir de la cible, avec accumulation des contributions par la règle de dérivation en chaîne. Les nœuds dont le gradient est nul sont ignorés.

Pour un graphe de `N` nœuds, ces passes ont une complexité temporelle au plus `O(N)` et utilisent `O(1)` de mémoire auxiliaire, sans compter le stockage du graphe (`O(N)`). Le filtrage des gradients nuls suppose des gradients de travail correctement réinitialisés et des dérivées locales finies.

## Compilation avec CMake

Prérequis : CMake 3.20 ou supérieur et un compilateur compatible C++17 (GCC, Clang ou MSVC). Sous Windows, utiliser par exemple MinGW-w64 ou Visual Studio avec les outils C++ installés. Vérifier que `cmake` et le compilateur choisi sont disponibles.

Toutes les commandes suivantes sont à exécuter depuis la racine du projet, là où se trouve `CMakeLists.txt`.

### Compiler uniquement le moteur

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=OFF
cmake --build build --config Debug
```

Sur une nouvelle configuration, ces commandes produisent une bibliothèque statique `micrograd` (`libmicrograd.a` avec GCC/Clang, `micrograd.lib` avec MSVC). Aucun `main.cpp` ni fichier de test n'est nécessaire.

### Compiler la démonstration et les tests

La démonstration et les tests du moteur se trouvent dans `micrograd/src/main.cpp` et `micrograd/tests/test.cpp`. Activer les deux options depuis la racine du dépôt.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=OFF -DMICROGRAD_BUILD_EXAMPLE=ON -DBUILD_TESTING=ON
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

| Cible / option | Rôle |
| --- | --- |
| `micrograd` | Bibliothèque statique du moteur, compilée systématiquement. |
| `MICROGRAD_BUILD_EXAMPLE` | Active l'exécutable `micrograd_demo` (désactivé par défaut). |
| `BUILD_TESTING` | Active l'exécutable `micrograd_tests` et les scénarios CTest (désactivé par défaut). |

Les options sont conservées dans le cache CMake. Pour revenir à la bibliothèque seule, reconfigurer avec `-DMICROGRAD_BUILD_EXAMPLE=OFF -DBUILD_TESTING=OFF`.

`target_include_directories()` rend le dossier `include/` accessible au moteur et aux exécutables qui se lient à lui. `target_link_libraries()` relie chaque exécutable à la bibliothèque : les sources du moteur n'ont donc pas à être répétées dans les cibles.

### Premier exemple

Contenu de `src/main.cpp` :

```cpp
#include <iostream>
#include "value.hpp"
#include "graphmanager.hpp"

using namespace MICROGRAD;

int main() {
    auto& graph = GraphManager::getCurrent();

    auto a = graph.newNode(2.0);
    auto b = graph.newNode(3.0);

    auto c = a + b;
    auto d = a * b;
    auto loss = c + d;

    graph.clearAllGrad();
    graph.setTarget(loss);
    graph.backPropagate();

    std::cout << "loss = " << loss.getData() << '\n';
    std::cout << "a.grad = " << a.getGradient() << '\n';
    std::cout << "b.grad = " << b.getGradient() << '\n';
}
```

Les opérations calculent directement leurs valeurs lors de la construction du graphe. Un nouveau `forward()` n'est donc pas nécessaire dans cet exemple.

Après compilation avec l'option `MICROGRAD_BUILD_EXAMPLE=ON`, lancer la démonstration :

```bash
# Linux / macOS, générateur mono-configuration (Make ou Ninja)
./build/micrograd_demo
```

```powershell
# Windows, générateur mono-configuration (MinGW / Ninja)
.\build\micrograd_demo.exe

# Windows, générateur multi-configuration (Visual Studio)
.\build\Debug\micrograd_demo.exe
```

Avec un générateur multi-configuration, `--config Debug` sélectionne la configuration à compiler ; `CMAKE_BUILD_TYPE` concerne principalement les générateurs mono-configuration. Pour une compilation optimisée, utiliser `Release` de manière cohérente dans les commandes de configuration, de build et de test.

Pour compiler directement avec GCC, exécuter cette commande depuis le dossier `micrograd/`.

```bash
g++ -std=c++17 -Iinclude src/value.cpp src/graphmanager.cpp src/normal.cpp src/main.cpp -o micrograd_demo
```

Sous Windows, ajouter l'extension `.exe` au fichier de sortie et le lancer depuis PowerShell.

Résultat attendu :

```text
loss = 11
a.grad = 4
b.grad = 3
```

## Utilisation de l'API

### Gestion des valeurs

| Méthode | Description |
| --- | --- |
| `graph.newNode(data)` | Crée un nœud feuille et retourne son handle `Value`. |
| `value.getId()` | Retourne l'identifiant du nœud. |
| `value.getData()` | Lit la valeur du nœud. |
| `value.getGradient()` | Lit son gradient stocké. |
| `value(newData)` | Modifie directement sa valeur. À utiliser sur les feuilles pour actualiser les entrées ou les paramètres. |
| `value.keepGrad(true)` | Conserve le gradient d'une feuille lors de la réinitialisation sélective. |
| `value.keepGrad(false)` | Désactive cette conservation. |

### Exécution du graphe

| Méthode | Description |
| --- | --- |
| `GraphManager::getCurrent()` | Retourne le gestionnaire global. |
| `graph.forward()` | Recalcule toutes les opérations sans modifier les feuilles ni les gradients. |
| `graph.forward(value)` | Recalcule les opérations à partir de l'identifiant donné. Les nœuds précédents doivent déjà être à jour. |
| `graph.setTarget(value)` | Sélectionne la sortie à différencier. |
| `graph.backPropagate()` | Calcule et accumule les contributions aux gradients. |
| `graph.clearAllGrad()` | Remet tous les gradients à zéro. |
| `graph.clearNonPersistentGad()` | Remet à zéro les gradients non conservés par `keepGrad(true)`. |
| `graph.clearAllData()` | Remet toutes les valeurs à zéro, y compris les paramètres. |
| `graph.clearAll()` | Remet toutes les valeurs et tous les gradients à zéro, sans supprimer les nœuds. |
| `graph.size()` | Retourne le nombre de nœuds stockés. |

> Le nom `clearNonPersistentGad()` correspond à l'API actuelle. Par défaut, le backward utilise le dernier nœud créé comme cible. Une cible explicitement sélectionnée reste active jusqu'au prochain appel à `setTarget()`.

### Contrat d'exécution

Le forward et le backward sont indépendants : aucune réinitialisation automatique des gradients n'est effectuée avant un backward.

Avant chaque backward, l'utilisateur doit choisir entre :

- `clearAllGrad()` pour obtenir des gradients indépendants des passes précédentes ;
- `clearNonPersistentGad()` pour conserver uniquement les gradients des feuilles marquées par `keepGrad(true)`.

Les gradients intermédiaires doivent être réinitialisés entre deux backward, même si aucun forward n'est effectué entre les deux. Après une modification des entrées ou des paramètres, il faut recalculer les opérations concernées avant de différencier la nouvelle sortie.

## Accumulation des gradients

Les deux modes ci-dessous utilisent les mêmes primitives. Ils peuvent être testés en remplaçant le contenu de `main()` dans le premier exemple. Chaque exemple est indépendant.

### Mode A — Plusieurs forward/backward sur un même graphe

Exemple d'un modèle linéaire avec un seul paramètre `w`, une prédiction `w * x` et une erreur quadratique. Le graphe est construit une fois puis réutilisé pour chaque exemple du batch.

```cpp
auto& graph = GraphManager::getCurrent();

auto w = graph.newNode(2.0);
auto x = graph.newNode(0.0);
auto y = graph.newNode(0.0);
w.keepGrad(true);

auto prediction = w * x;
auto error = prediction - y;
auto loss = error * error;
graph.setTarget(loss);

const double inputs[] = {1.0, 2.0, 3.0};
const double labels[] = {1.0, 1.0, 5.0};
const int batchSize = 3;
const double learningRate = 0.1;

graph.clearAllGrad();

for (int i = 0; i < batchSize; ++i) {
    x(inputs[i]);
    y(labels[i]);

    graph.forward();
    graph.clearNonPersistentGad();
    graph.backPropagate();
}

// Gradient accumulé : 20
std::cout << "w.grad = " << w.getGradient() << '\n';

// Mise à jour à partir du gradient moyen du batch.
w(w.getData() - learningRate * w.getGradient() / batchSize);
std::cout << "w = " << w.getData() << '\n';
```

Les poids restent constants durant le batch. Les gradients individuels (2, 12 et 6) sont additionnés, puis leur moyenne est utilisée pour la mise à jour. Le poids obtenu est d'environ `1.33333`. Au début du batch suivant, appeler `clearAllGrad()`.

### Mode B — Plusieurs backward sur un même forward

Lorsque les données et les paramètres n'ont pas changé, plusieurs sorties peuvent être différenciées sans recalculer les valeurs du graphe.

```cpp
auto& graph = GraphManager::getCurrent();

auto a = graph.newNode(2.0);
auto b = graph.newNode(3.0);
a.keepGrad(true);
b.keepGrad(true);

auto c = a * b;
auto loss1 = c + c;
auto loss2 = c * a;

graph.forward();
graph.clearAllGrad();

graph.setTarget(loss1);
graph.backPropagate();

// Conserver les gradients de a et b, effacer ceux des intermédiaires.
graph.clearNonPersistentGad();
graph.setTarget(loss2);
graph.backPropagate();

std::cout << a.getGradient() << '\n'; // 18
std::cout << b.getGradient() << '\n'; // 8
```

Les gradients obtenus correspondent à ceux de `loss1 + loss2`. Pour calculer les gradients des deux sorties indépendamment, utiliser `clearAllGrad()` entre les backward à la place de la réinitialisation sélective.

## Tests

Les tests sont indépendants du programme de démonstration. Le fichier `tests/test.cpp` fourni contient des scénarios utilisant uniquement la bibliothèque standard C++ et une fonction de comparaison numérique `expectNear()`. Contrairement à `assert()`, ces vérifications restent actives en mode Release.

Activer et exécuter les tests avec CMake et CTest :

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DNEURAL_BUILD=OFF -DBUILD_TESTING=ON
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

Pour lister les tests ou exécuter seulement celui de l'accumulation :

```bash
ctest --test-dir build -C Debug -N
ctest --test-dir build -C Debug -R batch_accumulation --output-on-failure
```

| Scénario CTest | Vérification |
| --- | --- |
| `empty_graph` | Forward et backward sur un graphe vide. |
| `operations` | Valeurs et gradients des quatre opérations arithmétiques. |
| `shared_dependencies` | Branches partagées, backward répété avec reset, annulation des contributions. |
| `unused_branch` | Branche inutilisée comportant une division par zéro. |
| `forward` | Recalcul complet et partiel des valeurs. |
| `batch_accumulation` | Accumulation des gradients, mise à jour du poids et nouveau batch. |
| `multiple_losses` | Plusieurs backward sur un forward, gradients indépendants et restriction de `keepGrad()`. |
| `persistent_leaf_target` | Accumulation sur une feuille utilisée comme cible. |
| `gradient_check` | Comparaison aux différences finies. |
| `default_target` | Sélection automatique de la dernière sortie. |

Le fichier de tests accepte un nom de scénario en argument. CTest démarre un processus indépendant pour chaque scénario afin d'isoler le singleton `GraphManager`. `clearAll()` ne vide pas le graphe et ne suffit donc pas à restaurer un état initial complet.

Pour ajouter un test, écrire une nouvelle fonction dans `tests/test.cpp`, l'associer à un nom dans son `main()` et enregistrer le même nom dans la liste `foreach` de `CMakeLists.txt`. CTest utilise le code de retour du programme pour détecter la réussite ou l'échec.

### Gradient checking

Les gradients peuvent être vérifiés numériquement par différences finies centrées :

```text
f'(x) ≈ (f(x + h) - f(x - h)) / (2h)
```

Le test modifie une feuille de `+h` puis `-h`, recalcule les valeurs à chaque fois, compare le résultat numérique au gradient du backward et restaure la valeur initiale. Les différences finies sont particulièrement utiles pour tester de nouvelles stratégies de dérivation.

## Limites actuelles et évolutions

- Calculs scalaires en `double` et opérations binaires uniquement.
- Accumulation des gradients réservée aux feuilles ; les gradients intermédiaires restent consultables jusqu'à leur réinitialisation.
- Cycle de vie du graphe et réinitialisation des gradients gérés manuellement. Le graphe n'est pas libéré par `clearAll()`.
- Un seul gestionnaire global ; pas de garantie de sûreté en cas d'accès concurrents.
- Les divisions par zéro et autres valeurs non finies ne font pas l'objet d'un traitement spécifique.

Évolutions envisagées : fonctions d'activation et autres opérations unaires, neurones et couches, optimiseur, automatisation des cycles d'entraînement, extension des tests de régression et gestion de la durée de vie des graphes.

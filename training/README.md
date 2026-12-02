# Training

Le module `training` regroupe les fonctions de perte, les optimiseurs et la boucle d’entraînement d’AI-MicroGrad. Il utilise les réseaux de `neural` et les opérations scalaires de `micrograd`. Toutes ses classes publiques se trouvent dans le namespace `TRAINING`.

Le réseau et la loss sont construits une fois dans le graphe. L’entraînement remplace ensuite les valeurs des entrées et des cibles, recalcule les opérations et accumule les gradients des paramètres avant chaque mise à jour.

[Documentation générale](../README.md)

> **État de la version documentée :** dans [optimizer.hpp](include/optimizer.hpp), l’appel à `setConfig(_config)` du constructeur d’`Optimizer` doit encore être terminé par un point-virgule. Cette erreur de syntaxe empêche actuellement la compilation de `training`. Les interfaces décrites ci-dessous correspondent aux déclarations présentes dans le projet.

## Composants

| Composant | Fichiers | Responsabilité |
| --- | --- | --- |
| `MSE`, `LossFunction`, `Loss` | [loss.hpp](include/loss.hpp), [loss.cpp](src/loss.cpp) | Construire la perte dans le graphe et conserver les feuilles des valeurs attendues. |
| `SGD`, `SgdConfig`, `Optimizer` | [optimizer.hpp](include/optimizer.hpp), [optimizer.cpp](src/optimizer.cpp) | Configurer la descente de gradient et modifier les paramètres existants. |
| `Trainer` | [trainer.hpp](include/trainer.hpp), [trainer.cpp](src/trainer.cpp) | Parcourir le dataset, former les batchs, calculer les gradients et déclencher les mises à jour. |

`Trainer` possède sa `Loss` et son `Optimizer`. Le réseau lui est fourni par référence. `LossFunction`, `OptimizerStrategy` et `OptimizerConfig` sont des `std::variant` ; les seules stratégies actuellement disponibles sont MSE et SGD.

## Compiler et lier le module

Depuis la racine du projet, avec CMake 3.20 ou supérieur et un compilateur C++17 :

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEURAL_BUILD=ON -DTRAINING_BUILD=ON -DBUILD_TESTING=OFF
cmake --build build --config Release --target training
```

La cible statique `training` regroupe `loss.cpp`, `optimizer.cpp` et `trainer.cpp`. Elle dépend de `neural`, qui dépend de `micrograd`. Ces dépendances sont transmises à l’application qui lie `training`.

Dans une application CMake qui a déjà intégré le dépôt avec `add_subdirectory` :

```cmake
target_link_libraries(mon_application PRIVATE training)
```

Les headers peuvent alors être inclus par leurs chemins depuis la racine du dépôt, par exemple `training/include/trainer.hpp` et `neural/include/network.hpp`.

## Format du dataset

`Trainer::train()` reçoit **deux `std::vector<double>` plats** :

- `inputs` contient les entrées de tous les samples, dans l’ordre des samples ;
- `expected` contient les valeurs attendues correspondantes, dans le même ordre.

Les valeurs d’un même sample sont contiguës. Les entrées et les cibles ne sont pas mélangées dans un seul vector.

### Exemple : deux entrées et une sortie par sample

| Sample | Entrées | Valeur attendue |
| --- | --- | --- |
| 0 | `0.0, 0.0` | `0.0` |
| 1 | `0.0, 1.0` | `1.0` |
| 2 | `1.0, 0.0` | `1.0` |

Les deux listes correspondantes sont :

```cpp
std::vector<double> inputs   {0.0, 0.0,  0.0, 1.0,  1.0, 0.0};
std::vector<double> expected {0.0,       1.0,       1.0};
```

Pour `N` samples, une dimension d’entrée `d_in` et une dimension de sortie `d_out`, les longueurs doivent être respectivement `N * d_in` et `N * d_out`. Les dimensions sont déduites de `network.getInputSize()` et `network.getOutputSize()`.

Chaque liste doit contenir uniquement des samples complets, et les deux listes doivent représenter le même nombre de samples. La taille d’un batch se mesure en **samples**, pas en doubles. Avec trois samples et une taille de batch de deux, l’entraînement effectue un batch de deux samples, puis un batch d’un sample.

Les valeurs initiales fournies au constructeur de `Network` servent à créer les feuilles d’entrée. Elles ne constituent pas un sample d’entraînement supplémentaire : seuls les samples transmis à `train()` sont parcourus.

## Utilisation minimale

L’exemple suivant crée un réseau à deux entrées, une couche cachée de trois neurones et une sortie. Il réalise un passage sur le dataset, puis calcule une prédiction. Il illustre l’API ; un passage ne constitue pas une garantie de convergence.

```cpp
#include <iostream>
#include <vector>

#include "neural/include/network.hpp"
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

    std::vector<double> inputs   {0.0, 0.0,  0.0, 1.0,  1.0, 0.0};
    std::vector<double> expected {0.0,       1.0,       1.0};

    trainer.train(network, inputs, expected, 2);

    const std::vector<double> query {1.0, 1.0};
    network.setInputs(query.cbegin(), query.cend());
    const auto prediction = network.predict();
    std::cout << prediction.front() << '\n';
}
```

Les tailles `{3, 1}` excluent la dimension d’entrée : celle-ci est déduite des deux valeurs initiales. Il faut fournir une activation par couche, couche de sortie comprise.

## API de `Trainer`

| Interface | Contrat |
| --- | --- |
| `Trainer(network, strategy, loss_function, config)` | Construit l’optimiseur configuré et la loss reliée aux sorties du réseau. Les feuilles attendues sont initialisées à zéro. |
| `train(network, inputs, expected, batch_size = 4)` | Réalise un passage sur le dataset dans son ordre actuel. Retourne `void`. |

Le réseau transmis à `train()` doit être **le même réseau que celui utilisé pour construire le `Trainer`**. La loss reste reliée aux sorties obtenues au moment de cette construction ; passer un autre réseau ne reconnecte pas automatiquement le graphe.

Un appel à `train()` correspond à une epoch lorsque les deux listes contiennent l’ensemble du dataset. Répéter les epochs relève actuellement de l’appelant. Le `Trainer` ne mélange pas les samples et ne retourne ni historique ni loss moyenne d’epoch.

Les deux listes sont reçues par valeur : passer des vecteurs existants sans les déplacer entraîne une copie de leurs données à chaque appel à `train()`. Dans ce cas, les listes restent disponibles chez l’appelant après l’entraînement.

### Déroulement d’un batch

| Moment | Opérations effectuées |
| --- | --- |
| Début du batch | Vérification des dimensions de la portion reçue, puis `clearAllGrad()` sur le graphe global. |
| Pour chaque sample | Modification des feuilles d’entrée et des cibles, sélection de la loss comme cible de dérivation, `forward()`, puis `backPropagate()`. |
| Après chaque backward | `clearNonPersistentGad()` efface les gradients intermédiaires tout en conservant ceux des poids et des biais. |
| Fin du batch | Un seul `optimizer.step()` avec un coefficient égal à l’inverse du nombre de samples effectivement traités. |

Les neurones marquent leurs poids et leurs biais avec `keepGrad(true)` lors de leur construction. Les paramètres restent constants durant un batch ; leurs gradients additionnent les contributions des samples. La mise à jour est effectuée après cette accumulation.

Le dernier batch peut être plus petit que `batch_size` et utilise sa taille réelle pour la normalisation. Pour neuf samples avec `batch_size = 4`, le découpage est `4 + 4 + 1`, soit trois mises à jour. Un dataset vide ne déclenche aucune mise à jour. Une taille de batch nulle provoque `std::invalid_argument`.

## API de la fonction de perte

### MSE

`MSE` calcule la moyenne des carrés des écarts **sur les coordonnées de sortie d’un sample** :

$$
L_s = \frac{1}{d_{\mathrm{out}}}
      \sum_{j=1}^{d_{\mathrm{out}}}
      \left(\hat{y}_{s,j} - y_{s,j}\right)^2.
$$

Son opérateur reçoit deux vecteurs de `MICROGRAD::Value`, non vides et de même longueur. Une entrée incompatible provoque `std::invalid_argument`.

### `Loss`

| Interface | Effet |
| --- | --- |
| `Loss(loss_function, outputs, expected_values)` | Crée les feuilles des cibles à partir d’un `std::vector<double>`, puis construit la loss à partir des sorties `Value`. |
| `setExpected(begin, end)` | Remplace les données des feuilles attendues sans créer de nouveaux nœuds. La plage doit avoir la dimension de sortie du réseau. |
| `getOutput()` | Retourne le handle `Value` de la loss scalaire. |

Une liste initiale de cibles vide signifie « créer une cible nulle pour chaque sortie ». Une liste non vide doit avoir exactement le nombre de sorties. Cette convention concerne la construction de `Loss` ; elle ne permet pas d’omettre les cibles d’un dataset non vide dans `train()`.

Le type `TRAINING::Iter` utilisé par `setExpected()` est `std::vector<double>::const_iterator`. Les plages suivent la convention `[begin, end)` et doivent être valides. `Network::setInputs()` utilise également une paire d’itérateurs constants vers des doubles.

Copier un `Value` copie son identifiant, pas le nœud correspondant. `getOutput()` peut donc retourner le handle par valeur tout en désignant la même loss. `GraphManager::setTarget()` accepte une référence constante à ce handle.

## API de l’optimiseur

### Types disponibles

| Type | Contenu actuel |
| --- | --- |
| `SgdConfig` | Un champ `double learning_rate`. |
| `OptimizerStrategy` | `std::variant<SGD>`. |
| `OptimizerConfig` | `std::variant<SgdConfig>`. |
| `LossFunction` | `std::variant<MSE>`. |

`SGD` reçoit un taux d’apprentissage à sa construction. `Optimizer` reçoit ensuite la stratégie et sa configuration. La configuration est appliquée pendant la construction : si son taux d’apprentissage diffère de celui transmis initialement à `SGD`, **la valeur de `SgdConfig` prend le dessus**. Utiliser la même valeur dans les deux arguments rend cette intention explicite.

| Interface | Effet |
| --- | --- |
| `SGD(learning_rate)` | Construit la stratégie de descente de gradient. |
| `Optimizer(strategy, config)` | Conserve la stratégie et lui applique sa configuration. |
| `step(parameters, norm_coeff = 1)` | Met à jour les paramètres transmis à partir de leurs gradients et du coefficient de normalisation. |
| `zeroGrad()` | Remet à zéro tous les gradients du graphe global. |
| `setConfig(config)` | Applique la configuration correspondant au type de stratégie actif. |

Pour un paramètre `theta`, SGD applique :

$$
\theta \leftarrow \theta - \eta\,c\,g_\theta,
$$

où `eta` est le taux d’apprentissage, `c` le `norm_coeff` transmis et `g_theta` le gradient accumulé. `step()` ne calcule pas les gradients et ne les réinitialise pas.

Lorsqu’un batch contient réellement `m` samples, `Trainer` transmet `c = 1/m`. Combinée à la moyenne déjà effectuée par MSE sur les sorties, la mise à jour correspond au gradient de :

$$
L_{\mathrm{batch}} = \frac{1}{m}\sum_{s=1}^{m}L_s.
$$

Ces deux normalisations portent sur des dimensions différentes : les sorties d’un sample, puis les samples du batch. Un appel direct à `Optimizer::step()` sans coefficient supplémentaire utilise `c = 1`.

Les paramètres sont transmis sous forme de handles `Value`. Leur copie dans un vector ne duplique pas les nœuds ; les modifications appliquées par SGD atteignent les paramètres du réseau existant.

## Contrats et limites actuelles

- **Validation préalable des données :** l’appelant doit fournir deux listes de samples complets. La validation globale actuelle compare des rapports, tandis que la divisibilité par les dimensions est vérifiée batch par batch. Deux listes représentant le même nombre fractionnaire de samples peuvent donc être rejetées après qu’un premier batch a déjà modifié les poids. Par exemple, deux listes de cinq doubles avec deux entrées, deux sorties et un batch de deux présentent ce cas.
- **Graphe global :** tous les réseaux et trainers utilisent le même `GraphManager`. Les réinitialisations de gradients affectent tous les nœuds concernés du graphe ; ce module ne fournit pas de contexte indépendant par réseau ni de garantie d’entraînement concurrent.
- **Réutilisation :** les opérations du réseau et de la loss sont conservées. `clearAll()` efface les données et gradients, mais ne supprime pas les nœuds. Reconstruire une loss ou un réseau ajoute des nœuds au graphe.
- **Recalcul :** modifier les paramètres avec SGD ne recalcule pas automatiquement les prédictions. `Network::predict()` exécute un nouveau forward avant de retourner les valeurs de sortie.
- **Stratégies :** seuls MSE et SGD sont implémentés. SGD ne valide pas encore la valeur du taux d’apprentissage ; momentum, Adam et autres stratégies ne sont pas fournis.
- **Interface :** le `Trainer` ne fournit pas de modification publique de son optimiseur après construction, de suivi de loss, de mélange du dataset, de sauvegarde du modèle ou de `NetworkManager`.
- **Déclaration incomplète :** `Loss::constructNewLoss()` est déclaré dans le header mais n’a pas de définition dans les sources actuelles. Cette méthode n’est pas une opération utilisable du module.
- **Tests :** le dossier ne contient pas encore de suite de tests dédiée à `training`. La configuration et les tests présents dans le dépôt sont décrits dans le [README général](../README.md).

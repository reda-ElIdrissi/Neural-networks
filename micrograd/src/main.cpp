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

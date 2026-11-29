#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include "value.hpp"
#include "graphmanager.hpp"

using namespace MICROGRAD;

// Unlike assert(), these checks remain active in Release builds.
void expectNear(double actual, double expected, const char* label,
                double tolerance = 1e-8) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance * std::max(1.0, std::abs(expected))) {
        std::cerr << label << ": expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("Value mismatch");
    }
}

void testEmptyGraph() {
    auto& g = GraphManager::getCurrent();
    g.forward();
    g.backPropagate();
    expectNear(static_cast<double>(g.size()), 0, "Graph size");
}

void testOperations() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    auto sum = a + b;
    auto difference = a - b;
    auto product = a * b;
    auto quotient = a / b;

    auto check = [&](Value& output, double value, double da, double db) {
        g.clearAllGrad();
        g.setTarget(output);
        g.backPropagate();
        expectNear(output.getData(), value, "Output");
        expectNear(a.getGradient(), da, "a.grad");
        expectNear(b.getGradient(), db, "b.grad");
    };
    check(sum, 5, 1, 1);
    check(difference, -1, 1, -1);
    check(product, 6, 3, 2);
    check(quotient, 2.0 / 3.0, 1.0 / 3.0, -2.0 / 9.0);
}

void testSharedDependencies() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    auto c = a + b;
    auto d = a * b;
    auto loss = c + d;
    g.setTarget(loss);
    for (int i = 0; i < 2; ++i) {
        g.clearAllGrad();
        g.backPropagate();
        expectNear(a.getGradient(), 4, "a.grad");
        expectNear(b.getGradient(), 3, "b.grad");
    }
    auto cancellation = c - c;
    g.clearAllGrad();
    g.setTarget(cancellation);
    g.backPropagate();
    expectNear(a.getGradient(), 0, "Cancelled a.grad");
    expectNear(b.getGradient(), 0, "Cancelled b.grad");
}

void testUnusedBranch() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    auto zero = g.newNode(0.0);
    auto unused = a / zero;
    (void)unused;
    auto loss = a + b;
    g.clearAllGrad();
    g.setTarget(loss);
    g.backPropagate();
    expectNear(a.getGradient(), 1, "a.grad");
    expectNear(b.getGradient(), 1, "b.grad");
    expectNear(zero.getGradient(), 0, "Unused leaf gradient");
}

void testForward() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    auto c = b + a;
    auto d = c * b;
    a(4.0);
    g.forward();
    expectNear(c.getData(), 7, "Full forward: c");
    expectNear(d.getData(), 21, "Full forward: d");
    b(5.0);
    g.forward(b);
    expectNear(c.getData(), 9, "Partial forward: c");
    expectNear(d.getData(), 45, "Partial forward: d");
}

void testBatchAccumulation() {
    auto& g = GraphManager::getCurrent();
    auto w = g.newNode(2.0);
    auto x = g.newNode(0.0);
    auto y = g.newNode(0.0);
    w.keepGrad(true);
    auto prediction = w * x;
    auto error = prediction - y;
    auto loss = error * error;
    g.setTarget(loss);
    g.clearAllGrad();

    const double inputs[] = {1, 2, 3};
    const double labels[] = {1, 1, 5};
    const double expected[] = {2, 14, 20};
    for (int i = 0; i < 3; ++i) {
        x(inputs[i]);
        y(labels[i]);
        g.forward();
        g.clearNonPersistentGad();
        g.backPropagate();
        expectNear(w.getGradient(), expected[i], "Accumulated w.grad");
    }
    w(w.getData() - 0.1 * w.getGradient() / 3.0);
    expectNear(w.getData(), 4.0 / 3.0, "Updated w");
    g.clearAllGrad();
    x(1.0);
    y(1.0);
    g.forward();
    g.clearNonPersistentGad();
    g.backPropagate();
    expectNear(w.getGradient(), 2.0 / 3.0, "Next batch w.grad");
    expectNear(static_cast<double>(g.size()), 6, "Reused graph size");
}

void testMultipleLosses() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    a.keepGrad(true);
    b.keepGrad(true);
    auto c = a * b;
    auto loss1 = c + c;
    auto loss2 = c * a;
    c.keepGrad(true); // Must have no effect on an intermediate node.
    g.forward();
    g.clearAllGrad();
    g.setTarget(loss1);
    g.backPropagate();
    expectNear(a.getGradient(), 6, "First loss: a.grad");
    expectNear(b.getGradient(), 4, "First loss: b.grad");
    g.clearNonPersistentGad();
    expectNear(c.getGradient(), 0, "Intermediate gradient reset");
    g.setTarget(loss2);
    g.backPropagate();
    expectNear(a.getGradient(), 18, "Both losses: a.grad");
    expectNear(b.getGradient(), 8, "Both losses: b.grad");
    g.clearAllGrad();
    g.backPropagate();
    expectNear(a.getGradient(), 12, "Independent second loss: a.grad");
    expectNear(b.getGradient(), 4, "Independent second loss: b.grad");
}

void testPersistentLeafTarget() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    a.keepGrad(true);
    b.keepGrad(true);
    auto loss = a + b;
    g.setTarget(loss);
    g.clearAllGrad();
    g.backPropagate();
    g.clearNonPersistentGad();
    g.setTarget(a);
    g.backPropagate();
    expectNear(a.getGradient(), 2, "Persistent leaf a as target");
    g.clearNonPersistentGad();
    g.setTarget(b);
    g.backPropagate();
    expectNear(b.getGradient(), 2, "Persistent leaf b as target");
    expectNear(a.getGradient(), 2, "Unaffected persistent leaf a");
}

void testGradientCheck() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    auto sum = a + b;
    auto difference = a - b;
    auto product = sum * difference;
    auto f = product / b;
    g.clearAllGrad();
    g.setTarget(f);
    g.backPropagate();
    auto check = [&](Value& v) {
        const double initial = v.getData();
        const double analytical = v.getGradient();
        constexpr double h = 1e-5;
        v(initial + h);
        g.forward();
        const double plus = f.getData();
        v(initial - h);
        g.forward();
        const double minus = f.getData();
        v(initial);
        g.forward();
        expectNear(analytical, (plus - minus) / (2 * h), "Numerical gradient", 1e-6);
    };
    check(a);
    check(b);
}

void testDefaultTarget() {
    auto& g = GraphManager::getCurrent();
    auto a = g.newNode(2.0);
    auto b = g.newNode(3.0);
    auto c = a + b;
    g.clearAllGrad();
    g.backPropagate();
    expectNear(a.getGradient(), 1, "First automatic target");
    auto d = c * a;
    (void)d;
    g.clearAllGrad();
    g.backPropagate();
    expectNear(a.getGradient(), 7, "New automatic target: a.grad");
    expectNear(b.getGradient(), 2, "New automatic target: b.grad");
}

int main(int argc, char** argv) {
    // CTest passes one scenario name and starts a fresh process per test.
    if (argc != 2) {
        std::cerr << "Usage: micrograd_tests <test_name>\n";
        return 1;
    }
    const std::string name = argv[1];
    try {
        if (name == "empty_graph") testEmptyGraph();
        else if (name == "operations") testOperations();
        else if (name == "shared_dependencies") testSharedDependencies();
        else if (name == "unused_branch") testUnusedBranch();
        else if (name == "forward") testForward();
        else if (name == "batch_accumulation") testBatchAccumulation();
        else if (name == "multiple_losses") testMultipleLosses();
        else if (name == "persistent_leaf_target") testPersistentLeafTarget();
        else if (name == "gradient_check") testGradientCheck();
        else if (name == "default_target") testDefaultTarget();
        else throw std::runtime_error("Unknown test: " + name);
        std::cout << name << ": PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << name << ": FAILED: " << e.what() << '\n';
        return 1;
    }
}

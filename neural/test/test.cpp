#include "neural/include/networkbuilder.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using NEURAL::DenseSpec;
using NEURAL::GeLUActivFunc;
using NEURAL::Network;
using NEURAL::NetworkBuilder;
using NEURAL::Shape;
using NEURAL::tanhActivFunc;

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void expectNear(double actual, double expected, const char* label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-10) {
        std::cerr << label << ": expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("Incorrect network output");
    }
}

double gelu(double x) {
    return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

void checkPrediction(Network& network, double x, double y) {
    const double hidden0 = std::tanh(x + 2.0 * y - 0.25);
    const double hidden1 = std::tanh(-x + 0.5 * y + 0.125);
    const auto prediction = network.predict();
    const auto& outputs = network.getOutputs();
    expect(prediction.size() == 2 && outputs.size() == 2, "Expected two outputs");
    expectNear(prediction[0], gelu(hidden0 - hidden1 + 0.5), "First prediction");
    expectNear(prediction[1], gelu(-0.5 * hidden0 + hidden1 - 0.25), "Second prediction");
    expectNear(outputs[0].getData(), prediction[0], "First output node");
    expectNear(outputs[1].getData(), prediction[1], "Second output node");
}

void testPrediction() {
    auto network = NetworkBuilder::make({0.5, -0.25}, Shape{1, 2, 1},
                                        DenseSpec{2, tanhActivFunc{}}, DenseSpec{2, GeLUActivFunc{}});
    expect(network.getDepth() == 2, "Expected two layers");
    const auto parameters = network.parameters();
    // Two weights followed by the bias for each neuron, in layer order.
    const std::vector<double> values = {
        1.0, 2.0, -0.25,
        -1.0, 0.5, 0.125,
        1.0, -1.0, 0.5,
        -0.5, 1.0, -0.25
    };
    expect(parameters.size() == values.size(), "Unexpected parameter count");
    for (std::size_t i = 0; i < values.size(); ++i) {
        parameters[i](values[i]);
    }

    checkPrediction(network, 0.5, -0.25);
    const auto firstOutputs = network.getOutputs();
    const std::vector<double> newInputs{-0.25, 0.75};
    network.setInputs(newInputs.cbegin(), newInputs.cend());
    checkPrediction(network, -0.25, 0.75);
    for (std::size_t i = 0; i < firstOutputs.size(); ++i) {
        expect(firstOutputs[i].getId() == network.getOutputs()[i].getId(), "Output node changed");
    }
}

template <class Operation>
void expectInvalidArgument(Operation operation, const char* label) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("Expected std::invalid_argument: ") + label);
}

void testValidation() {
    expectInvalidArgument([] { NetworkBuilder::make({1.0}, Shape{1, 1, 1}); }, "no layers");
    expectInvalidArgument([] {
        NetworkBuilder::make({}, Shape{1, 0, 1}, DenseSpec{1, tanhActivFunc{}});
    }, "no inputs");
    expectInvalidArgument([] {
        NetworkBuilder::make({1.0}, Shape{1, 1, 1}, DenseSpec{0, tanhActivFunc{}});
    }, "empty first layer");
    expectInvalidArgument([] {
        NetworkBuilder::make({1.0}, Shape{1, 1, 1}, DenseSpec{1, tanhActivFunc{}}, DenseSpec{0, GeLUActivFunc{}});
    }, "empty second layer");

    auto network = NetworkBuilder::make({0.5}, Shape{1, 1, 1}, DenseSpec{1, tanhActivFunc{}});
    const auto parameters = network.parameters();
    parameters.at(0)(1.0);
    parameters.at(1)(0.0);
    const std::vector<double> invalidInputs{0.0, 1.0};
    expectInvalidArgument([&] {
        network.setInputs(invalidInputs.cbegin(), invalidInputs.cend());
    }, "wrong input size");
    expectNear(network.predict().at(0), std::tanh(0.5), "Output after rejected input");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: neural_tests <scenario>");
        const std::string scenario = argv[1];
        if (scenario == "neural_prediction") testPrediction();
        else if (scenario == "neural_validation") testValidation();
        else throw std::invalid_argument("Unknown scenario: " + scenario);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

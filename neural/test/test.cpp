#include "neural/include/networkbuilder.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using NEURAL::DenseSpec;
using NEURAL::ConvTransSpec;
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

void testConvTranspose() {
    auto network = NetworkBuilder::make({1, 2, 3, 4}, Shape{1, 2, 2},
        ConvTransSpec{2, 0, 1, 1, tanhActivFunc{}});
    const auto params = network.parameters();
    // Kernel rows [0.1, 0.2], [0.3, 0.4], followed by one shared bias.
    const std::vector<double> weights{0.1, 0.3, 0.2, 0.4, 0.05};
    expect(params.size() == weights.size(), "Unexpected transposed filter size");
    for (std::size_t i = 0; i < weights.size(); ++i) params[i](weights[i]);
    const auto values = network.predict();
    const std::vector<double> sums{0.1, 0.4, 0.4, 0.6, 2.0, 1.6, 0.9, 2.4, 1.6};
    expect(values.size() == sums.size(), "Expected 3x3 output");
    for (std::size_t i = 0; i < sums.size(); ++i)
        expectNear(values[i], std::tanh(sums[i] + 0.05), "Overlapping kernels");

    auto& graph = MICROGRAD::GraphManager::getCurrent();
    graph.setTarget(network.getOutputs()[4]);
    graph.backPropagate();
    const std::vector<double> derivatives{4, 2, 3, 1, 1};
    for (std::size_t i = 0; i < params.size(); ++i)
        expectNear(params[i].getGradient(), derivatives[i] * (1 - values[4] * values[4]),
                   "Center pixel gradient");

    auto sparse = NetworkBuilder::make({1, 2, 3, 4}, Shape{2, 2, 1},
        ConvTransSpec{1, 0, 2, 2, tanhActivFunc{}});
    const auto filters = sparse.parameters();
    const std::vector<double> coefficients{1, -1, 0.5, -2, 1, 0.25};
    expect(filters.size() == coefficients.size(), "Expected two filters with two channels");
    for (std::size_t i = 0; i < filters.size(); ++i) filters[i](coefficients[i]);
    const auto pixels = sparse.predict();
    const std::vector<double> expected{-1.5, 0.5, -1.5, 1.25, 0.25, 0.25};
    expect(pixels.size() == expected.size(), "Expected two 3x1 outputs");
    for (std::size_t i = 0; i < pixels.size(); ++i)
        expectNear(pixels[i], std::tanh(expected[i]), "Channel order or stride gap");
}

void testDecoder() {
    auto cropped = NetworkBuilder::make({1}, Shape{1, 1, 1},
        ConvTransSpec{3, 1, 2, 1, tanhActivFunc{}, 1});
    const auto params = cropped.parameters();
    for (std::size_t i = 0; i < 9; ++i) params.at(i)(i * 0.1);
    const auto values = cropped.predict();
    const std::vector<double> expected{0.4, 0.7, 0.5, 0.8};
    expect(values.size() == expected.size(), "Expected 2x2 output");
    for (std::size_t i = 0; i < values.size(); ++i)
        expectNear(values[i], std::tanh(expected[i]), "Padding or output padding");

}

void testValidation() {
    for (const auto& spec : {
        ConvTransSpec{0, 0, 1, 1, tanhActivFunc{}},
        ConvTransSpec{1, 0, 0, 1, tanhActivFunc{}},
        ConvTransSpec{1, 0, 1, 0, tanhActivFunc{}},
        ConvTransSpec{2, 1, 1, 1, tanhActivFunc{}},
        ConvTransSpec{3, 1, 2, 1, tanhActivFunc{}, 2}
    }) {
        expectInvalidArgument([&] {
            NetworkBuilder::prepareData(1, Shape{1, 1, 1}, spec);
        }, "invalid transposed convolution");
    }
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
        else if (scenario == "neural_conv_transpose") testConvTranspose();
        else if (scenario == "neural_decoder") testDecoder();
        else if (scenario == "neural_validation") testValidation();
        else throw std::invalid_argument("Unknown scenario: " + scenario);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

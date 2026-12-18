#include "AutoEncoder.hpp"
#include <algorithm>
#include <climits>

namespace ML {
    void AutoEncoder::selectLatentLayer(Snapshot& snapshot) {
        const auto& layers = snapshot.configs;
        if (layers.size() < 2 || layers.back().output_size != snapshot.data.input_size)
            throw std::invalid_argument("Expected an autoencoder with matching input and output sizes");
        if (!snapshot.latentLayer) {
            // Older manifests lack a marker. Use the first smallest hidden layer.
            const auto smallest = std::min_element(layers.begin(), layers.end() - 1,
                [](const auto& a, const auto& b) { return a.output_size < b.output_size; });
            snapshot.latentLayer = static_cast<unsigned long>(smallest - layers.begin());
        }
        if (*snapshot.latentLayer >= layers.size() - 1)
            throw std::invalid_argument("The latent layer must be followed by a decoder");
    }

    void AutoEncoder::train(std::vector<double>& inputs, unsigned long batchSize, unsigned long epochs) {
        if (network().getInputSize() != network().getOutputSize())
            throw std::invalid_argument("Reconstruction requires matching input and output sizes");
        if (inputs.empty() || inputs.size() % network().getInputSize() != 0)
            throw std::invalid_argument("Expected one or more complete input samples");
        if (!batchSize || !epochs || batchSize > ULONG_MAX / network().getInputSize())
            throw std::invalid_argument("Invalid batch size or epoch count");
        NetworkManager::train(inputs, inputs, batchSize, epochs);
    }

    std::vector<MICROGRAD::Value> AutoEncoder::encode(const std::vector<double>& inputs) {
        network().setInputs(inputs.begin(), inputs.end());
        return encode();
    }

    std::vector<MICROGRAD::Value> AutoEncoder::encode() {
        const auto& latent = network().getLayerOutputs(getLatentLayer());
        MICROGRAD::GraphManager::getCurrent().forwardTo(latent.back());
        return latent;
    }

    std::vector<MICROGRAD::Value> AutoEncoder::decode() {
        const auto& latent = network().getLayerOutputs(getLatentLayer());
        MICROGRAD::GraphManager::getCurrent().forward(latent.back());
        return network().getOutputs();
    }

    void AutoEncoder::setLatentSpace(std::vector<double> values) {
        network().setLayerOutputs(std::move(values), getLatentLayer());
    }
}

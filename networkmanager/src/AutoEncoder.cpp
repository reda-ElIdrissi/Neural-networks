#include "AutoEncoder.hpp"

namespace ML {
    void AutoEncoder::train(std::vector<double>& inputs, unsigned long batchSize, unsigned long epochs) {
        if (network().getInputSize() != network().getOutputSize())
            throw std::invalid_argument("Reconstruction requires matching input and output sizes");
        NetworkManager::train(inputs, inputs, batchSize, epochs);
    }

    std::vector<MICROGRAD::Value> AutoEncoder::encode(const std::vector<double>& inputs) {
        network().setInputs(inputs.begin(), inputs.end());
        return encode();
    }

    std::vector<MICROGRAD::Value> AutoEncoder::encode() {
        const auto& latent = network().getLayerOutputs(latentLayer);
        MICROGRAD::GraphManager::getCurrent().forwardTo(latent.back());
        return latent;
    }

    std::vector<MICROGRAD::Value> AutoEncoder::decode() {
        const auto& latent = network().getLayerOutputs(latentLayer);
        MICROGRAD::GraphManager::getCurrent().forward(latent.back());
        return network().getOutputs();
    }

    void AutoEncoder::setLatentSpace(std::vector<double> values) {
        network().setLayerOutputs(std::move(values), latentLayer);
    }
}

#pragma once

#include "NetworkManager.hpp"
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ML {
    class AutoEncoder : public NetworkManager {
        static void selectLatentLayer(Snapshot& snapshot);
        void prepareImport(Snapshot& snapshot) const override { selectLatentLayer(snapshot); }
        static Snapshot loadAutoEncoder(unsigned long id, std::optional<unsigned long> layer);

    public:
        AutoEncoder(unsigned long id, TRAINING::OptimizerStrategy optimizer,
                    TRAINING::LossFunction loss, TRAINING::OptimizerConfig config,
                    std::optional<unsigned long> latentLayer = std::nullopt);

        unsigned long getLatentLayer() const { return latentLayer.value(); }

        std::vector<MICROGRAD::Value> getLatentLayerOutput(){return network().getLayerOutputs(getLatentLayer());}

        // Zero-based index of the last encoder layer.
        template<typename... Layers>
        AutoEncoder(unsigned long latentLayer, std::string name, NEURAL::Shape shape,
                    std::vector<double> inputs, TRAINING::OptimizerStrategy optimizer,
                    TRAINING::LossFunction loss, TRAINING::OptimizerConfig config, Layers... layers)
            : NetworkManager(std::move(name), shape, std::move(inputs), optimizer, loss, config, layers...) {
            if (latentLayer >= network().getDepth() - 1)
                throw std::invalid_argument("The latent layer must be followed by a decoder");
            this->latentLayer = latentLayer;
        }

        template<typename... Layers>
        AutoEncoder(unsigned long latentLayer, std::vector<double> inputs, NEURAL::Shape shape,
                    Layers... layers)
            : AutoEncoder(latentLayer, "autoencoder", shape, std::move(inputs),
                          TRAINING::SGD{0.01}, TRAINING::MSE{}, TRAINING::SgdConfig{0.01},
                          layers...) {}

        using NetworkManager::train;
        void train(std::vector<double>& inputs, unsigned long batchSize = 4, unsigned long epochs = 15);
        std::vector<MICROGRAD::Value> encode();
        std::vector<MICROGRAD::Value> encode(const std::vector<double>& inputs);
        std::vector<MICROGRAD::Value> decode();
        void setLatentSpace(std::vector<double> values);
    };
}

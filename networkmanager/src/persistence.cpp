#include "include/NetworkManager.hpp"
#include "include/AutoEncoder.hpp"
#include "networkressourcebridge.hpp"
#include "ressourcemanager.hpp"
#include <algorithm>
#include <climits>
#include <optional>
#include <stdexcept>

namespace ML {
    namespace {
        void restoreParameters(NEURAL::Network& model, const std::vector<double>& values) {
            const auto parameters = model.parameters();
            if (parameters.size() != values.size())
                throw std::runtime_error("Unexpected model parameter count");
            for (std::size_t i = 0; i < parameters.size(); ++i)
                parameters[i](values[i]);
        }

        bool sameLayer(const NEURAL::SpecArgs& lhs, const NEURAL::SpecArgs& rhs) {
            if (lhs.index() != rhs.index()) return false;
            if (const auto* dense = std::get_if<NEURAL::DenseSpec>(&lhs)) {
                const auto& other = std::get<NEURAL::DenseSpec>(rhs);
                return dense->size == other.size && dense->function.index() == other.function.index();
            }
            const auto sameKernel = [](const auto& a, const auto& b) {
                return a.kernel_size == b.kernel_size && a.padding == b.padding &&
                       a.stride == b.stride && a.function.index() == b.function.index();
            };
            if (const auto* conv = std::get_if<NEURAL::Conv2DSpec>(&lhs)) {
                const auto& other = std::get<NEURAL::Conv2DSpec>(rhs);
                return conv->filters == other.filters && sameKernel(*conv, other);
            }
            if (const auto* conv = std::get_if<NEURAL::ConvTransSpec>(&lhs)) {
                const auto& other = std::get<NEURAL::ConvTransSpec>(rhs);
                return conv->filters == other.filters && conv->output_padding == other.output_padding &&
                       sameKernel(*conv, other);
            }
            if (const auto* pool = std::get_if<NEURAL::AvPool2DSpec>(&lhs))
                return sameKernel(*pool, std::get<NEURAL::AvPool2DSpec>(rhs));
            return false;
        }
    }

    void NetworkManager::exportModel() {
        auto resource = LOADER::NetworkRessourceBridge::translate(data);
        resource.latent_layer = latentLayer;
        const auto parameters = model.parameters();
        resource.parameters.reserve(parameters.size());
        for (const auto& parameter : parameters)
            resource.parameters.push_back(parameter.getData());
        LOADER::RessourceManager{}.save(std::move(resource));
    }

    std::vector<std::string> NetworkManager::viewModels() {
        return LOADER::RessourceManager{}.viewModels();
    }

    void NetworkManager::importNewModel(std::string path) {
        LOADER::RessourceManager{}.importModel(std::move(path));
    }

    NetworkManager::Snapshot NetworkManager::loadSnapshot(unsigned long id) {
        if (id > LONG_MAX)
            throw std::out_of_range("Unknown model id");
        auto resource = LOADER::RessourceManager{}.load(static_cast<long>(id));
        auto loaded = LOADER::NetworkRessourceBridge::translate(resource);
        auto configs = NEURAL::NetworkBuilder::prepareData(loaded);
        for (std::size_t i = 0; i < configs.size(); ++i) {
            const auto& saved = resource.layer_config[i];
            const auto& computed = configs[i];
            if (saved.input_size != computed.input_size || saved.output_size != computed.output_size ||
                saved.layer_size != computed.layer_size)
                throw std::runtime_error("Saved layer dimensions do not match the model");
        }
        return {std::move(loaded), std::move(configs), std::move(resource.parameters), resource.latent_layer};
    }

    NetworkManager::NetworkManager(Snapshot snapshot, TRAINING::OptimizerStrategy strategy,
                                   TRAINING::LossFunction loss, TRAINING::OptimizerConfig config)
        : model(std::move(snapshot.configs), std::vector<double>(snapshot.data.input_size)),
          trainer(model, strategy, loss, config), data(std::move(snapshot.data)),
          latentLayer(snapshot.latentLayer) {
        restoreParameters(model, snapshot.parameters);
    }

    NetworkManager::NetworkManager(unsigned long id, TRAINING::OptimizerStrategy strategy,
                                   TRAINING::LossFunction loss, TRAINING::OptimizerConfig config)
        : NetworkManager(loadSnapshot(id), strategy, loss, config) {}

    NetworkManager::Snapshot AutoEncoder::loadAutoEncoder(unsigned long id,
                                                        std::optional<unsigned long> layer) {
        auto snapshot = loadSnapshot(id);
        if (layer) snapshot.latentLayer = layer;
        selectLatentLayer(snapshot);
        return snapshot;
    }

    AutoEncoder::AutoEncoder(unsigned long id, TRAINING::OptimizerStrategy optimizer,
                             TRAINING::LossFunction loss, TRAINING::OptimizerConfig config,
                             std::optional<unsigned long> layer)
        : NetworkManager(loadAutoEncoder(id, layer), optimizer, loss, config) {}

    void NetworkManager::importModel(unsigned long id) {
        auto snapshot = loadSnapshot(id);
        prepareImport(snapshot);
        auto& loaded = snapshot.data;
        const bool reuse = data.input_size == loaded.input_size &&
                           data.shape.channels == loaded.shape.channels &&
                           data.shape.width == loaded.shape.width && data.shape.height == loaded.shape.height &&
                           std::equal(data.layers.begin(), data.layers.end(),
                                      loaded.layers.begin(), loaded.layers.end(), sameLayer);

        // Avoid adding nodes to the global graph when only the weights changed.
        if (reuse) {
            restoreParameters(model, snapshot.parameters);
        } else {
            NEURAL::Network restored(std::move(snapshot.configs), std::vector<double>(loaded.input_size));
            restoreParameters(restored, snapshot.parameters);
            trainer.bind(restored);
            model = std::move(restored);
        }
        latentLayer = snapshot.latentLayer;
        data = std::move(loaded);
    }
}

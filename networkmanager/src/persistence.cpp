#include "include/NetworkManager.hpp"
#include "networkressourcebridge.hpp"
#include "ressourcemanager.hpp"
#include <climits>
#include <optional>
#include <stdexcept>

namespace ML {
    namespace {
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

    void NetworkManager::importModel(unsigned long id) {
        if (id > LONG_MAX)
            throw std::out_of_range("Unknown model id");
        auto resource = LOADER::RessourceManager{}.load(static_cast<long>(id));
        auto loaded = LOADER::NetworkRessourceBridge::translate(resource);
        auto configs = NEURAL::NetworkBuilder::prepareData(loaded);
        bool reuse = data.input_size == loaded.input_size && data.layers.size() == loaded.layers.size() &&
                     data.shape.channels == loaded.shape.channels && data.shape.width == loaded.shape.width &&
                     data.shape.height == loaded.shape.height;
        for (std::size_t i = 0; i < configs.size(); ++i) {
            const auto& saved = resource.layer_config[i];
            const auto& computed = configs[i];
            if (saved.input_size != computed.input_size || saved.output_size != computed.output_size ||
                saved.layer_size != computed.layer_size)
                throw std::runtime_error("Saved layer dimensions do not match the model");
            reuse = reuse && sameLayer(data.layers[i], loaded.layers[i]);
        }

        // Avoid adding nodes to the global graph when only the weights changed.
        std::optional<NEURAL::Network> restored;
        if (!reuse)
            restored.emplace(std::move(configs), std::vector<double>(loaded.input_size));
        const auto parameters = restored ? restored->parameters() : model.parameters();
        if (parameters.size() != resource.parameters.size())
            throw std::runtime_error("Unexpected model parameter count");
        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters[i](resource.parameters[i]);

        if (restored) {
            trainer.bind(*restored);
            model = std::move(*restored);
        }
        data = std::move(loaded);
    }
}

#include "include/networkressourcebridge.hpp"
#include "neural/include/networkbuilder.hpp"
#include <stdexcept>
#include <type_traits>

namespace LOADER {
namespace {
    NEURAL::Activation decodeActivation(SerializedActivationFunction function) {
        switch (function) {
            case SerializedActivationFunction::TANH: return NEURAL::tanhActivFunc{};
            case SerializedActivationFunction::GELU: return NEURAL::GeLUActivFunc{};
            case SerializedActivationFunction::SOFTMAX: return NEURAL::SoftMaxActivFunc{};
        }
        throw std::invalid_argument("Unknown activation function");
    }

    SerializedActivationFunction encodeActivation(const NEURAL::Activation& function) {
        if (std::holds_alternative<NEURAL::tanhActivFunc>(function))
            return SerializedActivationFunction::TANH;
        if (std::holds_alternative<NEURAL::GeLUActivFunc>(function))
            return SerializedActivationFunction::GELU;
        if (std::holds_alternative<NEURAL::SoftMaxActivFunc>(function))
            return SerializedActivationFunction::SOFTMAX;
        throw std::invalid_argument("Unknown activation function");
    }
}

NEURAL::ModelData NetworkRessourceBridge::translate(const NetworkRessource& res) {
    NEURAL::ModelData data{res.shape, res.name, res.version, res.input_size, {}};
    data.layers.reserve(res.layer_config.size());

    for (const auto& layer : res.layer_config) {
        const auto function = decodeActivation(layer.function);
        if (layer.type == SerializedLayerType::DENSE) {
            data.layers.emplace_back(NEURAL::DenseSpec{layer.layer_size, function});
            continue;
        }
        if (layer.type != SerializedLayerType::CONV2D &&
            layer.type != SerializedLayerType::AVERAGE_POOLING)
            throw std::invalid_argument("Unknown layer type");
        if (!layer.kernel_config)
            throw std::invalid_argument("Missing kernel configuration");

        const auto& kernel = *layer.kernel_config;
        if (kernel.kernel_width != kernel.kernel_height ||
            kernel.padding_width != kernel.padding_height ||
            kernel.stride_width != kernel.stride_height)
            throw std::invalid_argument("Layer specs require symmetric kernel, padding and stride");
        if (!kernel.kernel_width || !kernel.stride_width)
            throw std::invalid_argument("Kernel size and stride must be positive");

        if (layer.type == SerializedLayerType::CONV2D) {
            data.layers.emplace_back(NEURAL::Conv2DSpec{
                kernel.kernel_width, kernel.padding_width, kernel.stride_width, kernel.filters, function});
        } else {
            data.layers.emplace_back(NEURAL::AvPool2DSpec{
                kernel.kernel_width, kernel.padding_width, kernel.stride_width, function});
        }
    }
    return data;
}

NetworkRessource NetworkRessourceBridge::translate(const NEURAL::ModelData& data) {
    NetworkRessource res{};
    res.name = data.name;
    res.shape = data.shape;
    res.version = data.version;
    res.input_size = data.input_size;
    res.layer_config.reserve(data.layers.size());

    auto shape = data.shape;
    // Dense layers read the preceding output size, including for the first layer.
    std::vector<NEURAL::LayerConfig> configs(1);
    configs.back().output_size = data.input_size;
    for (const auto& layer : data.layers) {
        std::visit([&](const auto& spec) {
            using T = std::decay_t<decltype(spec)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                throw std::invalid_argument("Empty layer specification");
            } else {
                LayerConfig result{};
                result.function = encodeActivation(spec.function);
                if constexpr (std::is_same_v<T, NEURAL::DenseSpec>) {
                    result.type = SerializedLayerType::DENSE;
                } else {
                    if (!spec.kernel_size || !spec.stride)
                        throw std::invalid_argument("Kernel size and stride must be positive");
                    unsigned long filters = 0;
                    if constexpr (std::is_same_v<T, NEURAL::Conv2DSpec>) {
                        result.type = SerializedLayerType::CONV2D;
                        filters = spec.filters;
                    } else {
                        result.type = SerializedLayerType::AVERAGE_POOLING;
                    }
                    result.kernel_config = KernelConfig{
                        filters, spec.kernel_size, spec.kernel_size, spec.padding, spec.padding,
                        spec.stride, spec.stride};
                }
                NEURAL::NetworkBuilder::handle(configs, shape, spec);
                const auto& config = configs.back();
                result.layer_size = config.layer_size;
                result.input_size = config.input_size;
                result.output_size = config.output_size;
                res.layer_config.push_back(result);
            }
        }, layer);
    }
    return res;
}
}

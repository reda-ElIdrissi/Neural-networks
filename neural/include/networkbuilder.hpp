#pragma once

#include "network.hpp"
#include "layerconfig.hpp"
#include "layerspecs.hpp"
#include <climits>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>


namespace NEURAL {

    class NetworkBuilder{


        static unsigned long volume(const Shape& shape) {
            if (!shape.channels || !shape.width || !shape.height ||
                shape.width > ULONG_MAX / shape.height / shape.channels)
                throw std::invalid_argument("Invalid spatial layer dimensions");
            return shape.width * shape.height * shape.channels;
        }

        static unsigned long extent(unsigned long size, unsigned long kernel,
                                    unsigned long padding, unsigned long stride) {
            if (!kernel || !stride || padding > (ULONG_MAX - size) / 2 ||
                kernel > size + 2 * padding)
                throw std::invalid_argument("Invalid kernel, padding or stride");
            return (size + 2 * padding - kernel) / stride + 1;
        }

        static void handle(std::vector<LayerConfig>& _configs, Shape& shape, const Conv2DSpec& spec){
            if (volume(shape) != _configs.back().output_size)
                throw std::invalid_argument("Convolution input shape mismatch");
            unsigned long output_width = extent(shape.width, spec.kernel_size, spec.padding, spec.stride);
            unsigned long output_height = extent(shape.height, spec.kernel_size, spec.padding, spec.stride);
            unsigned long output_channels = spec.filters;

            Conv2DConfig _connection_config{shape.channels, shape.width, shape.height, spec.filters,spec.kernel_size, spec.kernel_size, spec.padding, spec.padding, spec.stride, spec.stride};
            LayerConfig config{spec.filters, volume({shape.channels, spec.kernel_size, spec.kernel_size}),
                               volume({output_channels, output_width, output_height}), spec.function, CONVOLUTION,_connection_config};
            shape.width = output_width;
            shape.height = output_height;
            shape.channels = output_channels;
            _configs.push_back(config);
        }

        static void handle(std::vector<LayerConfig>& configs, Shape& shape, const ConvTransSpec& spec) {
            if (volume(shape) != configs.back().output_size)
                throw std::invalid_argument("Transposed convolution input shape mismatch");

            ConvTranspose2DConfig connection{shape.channels, shape.width, shape.height, spec.filters,
                spec.kernel_size, spec.kernel_size, spec.padding, spec.padding,
                spec.stride, spec.stride, spec.output_padding};
            const Shape output{spec.filters, connection.outputWidth(), connection.outputHeight()};
            configs.push_back({spec.filters, volume({shape.channels, spec.kernel_size, spec.kernel_size}),
                               volume(output), spec.function, CONV_TRANSPOSE2D, connection});
            shape = output;
        }

        static void handle(std::vector<LayerConfig>& _configs, Shape&, const DenseSpec& spec){
            if (spec.size == 0)
                throw std::invalid_argument("Dense layer size must be positive");

            DenseConfig _connection_config;

            LayerConfig config{spec.size,  _configs.back().output_size , spec.size, spec.function, DENSE,_connection_config};
            _configs.push_back(config);
        }

        static void handle(std::vector<LayerConfig>& _configs, Shape& shape, const AvPool2DSpec& spec){

            if (volume(shape) != _configs.back().output_size)
                throw std::invalid_argument("Pooling input shape mismatch");
            unsigned long output_width = extent(shape.width, spec.kernel_size, spec.padding, spec.stride);
            unsigned long output_height = extent(shape.height, spec.kernel_size, spec.padding, spec.stride);


            AveragePooling2DConfig _connection_config{shape.channels, shape.width, shape.height,spec.kernel_size, spec.kernel_size, spec.padding, spec.padding, spec.stride, spec.stride};
            LayerConfig config{0, volume({shape.channels, spec.kernel_size, spec.kernel_size}),
                               volume({shape.channels, output_width, output_height}), spec.function, POOLING,_connection_config};
            shape.width = output_width;
            shape.height = output_height;

            _configs.push_back(config);
        }

        static void handle(std::vector<LayerConfig>&, Shape&, std::monostate) {
            throw std::invalid_argument("Empty layer specification");
        }


        public:
            static std::vector<LayerConfig> prepareData(const ModelData& data) {
                std::vector<LayerConfig> configs(1);
                configs.back().output_size = data.input_size;
                auto shape = data.shape;
                for (const auto& layer : data.layers) {
                    std::visit([&](const auto& spec) { handle(configs, shape, spec); }, layer);
                }
                configs.erase(configs.begin());
                return configs;
            }

            template<typename... Args>
            static std::vector<LayerConfig> prepareData( unsigned long input_size , Shape shape, Args... args){
                return prepareData(ModelData{shape, {}, 1, input_size, {args...}});
            }

            template<typename... Args>
            static Network make(std::initializer_list<double> inputs, Shape shape, Args... args) {
                return make(std::vector<double>(inputs), shape, args...);
            }

            template<typename... Args>
            static Network make(std::vector<double> _inputs, Shape shape, Args... args){

                if (_inputs.size() > ULONG_MAX)
                    throw std::length_error("Network input is too large");
                auto configs = prepareData(static_cast<unsigned long>(_inputs.size()), shape, args...);

                return Network(std::move(configs), std::move(_inputs));
            }

            template<typename... Args>
            static Network make(std::vector<MICROGRAD::Value> _inputs, Shape shape, Args... args){

                if (_inputs.size() > ULONG_MAX)
                    throw std::length_error("Network input is too large");
                auto configs = prepareData(static_cast<unsigned long>(_inputs.size()), shape, args...);

                return Network(std::move(configs), std::move(_inputs));
            }



    };
}

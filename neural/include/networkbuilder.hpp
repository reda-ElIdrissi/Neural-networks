#pragma once

#include "network.hpp"
#include "layerconfig.hpp"
#include "layerspecs.hpp"
#include <stdexcept>


namespace LOADER {
    class NetworkRessourceBridge;
}

namespace NEURAL {

    class NetworkBuilder{


        friend class LOADER::NetworkRessourceBridge;
        template<typename... Args>
        //handles convolution layers
        static void handle(std::vector<LayerConfig>& _configs, Shape& shape, Conv2DSpec spec,  Args... args){
            unsigned long output_width = (unsigned long) ((shape.width + spec.padding*2 - spec.kernel_size) / spec.stride) + 1;
            unsigned long output_height = (unsigned long) ((shape.height + spec.padding*2- spec.kernel_size) / spec.stride) + 1;
            unsigned long output_channels = spec.filters;

            Conv2DConfig _connection_config{shape.channels, shape.width, shape.height, spec.filters,spec.kernel_size, spec.kernel_size, spec.padding, spec.padding, spec.stride, spec.stride};
            LayerConfig config{spec.filters, spec.kernel_size*spec.kernel_size*shape.channels, output_width*output_height*output_channels, spec.function, CONVOLUTION,_connection_config};
            shape.width = output_width;
            shape.height = output_height;
            shape.channels = output_channels;
            _configs.push_back(config);
            handle(_configs, shape, args...);


        }

        //handles dense layers
        template<typename... Args>
        static void handle(std::vector<LayerConfig>& _configs, Shape& shape, DenseSpec spec, Args... args){
            if (spec.size == 0)
                throw std::invalid_argument("Dense layer size must be positive");

            DenseConfig _connection_config;

            LayerConfig config{spec.size,  _configs.back().output_size , spec.size, spec.function, DENSE,_connection_config};
            _configs.push_back(config);
            handle(_configs, shape, args...);

        }

        //handles Pooling Layer
        template<typename... Args>
        static void handle(std::vector<LayerConfig>& _configs, Shape& shape, AvPool2DSpec spec, Args... args){

            unsigned long output_width = (unsigned long) ((shape.width + spec.padding*2 - spec.kernel_size) / spec.stride) + 1;
            unsigned long output_height = (unsigned long) ((shape.height + spec.padding*2- spec.kernel_size) / spec.stride) + 1;


            AveragePooling2DConfig _connection_config{shape.channels, shape.width, shape.height,spec.kernel_size, spec.kernel_size, spec.padding, spec.padding, spec.stride, spec.stride};
            LayerConfig config{0, spec.kernel_size*spec.kernel_size*shape.channels, output_width*output_height*shape.channels, spec.function, POOLING,_connection_config};
            shape.width = output_width;
            shape.height = output_height;

            _configs.push_back(config);
            handle(_configs, shape, args...);
        }

        static void handle(std::vector<LayerConfig>& _configs, Shape& shape){

                return;
        }


        public:
            template<typename... Args>
            static std::vector<LayerConfig> prepareData( unsigned long input_size , Shape shape, Args... args){
                LayerConfig init{};
                init.output_size = input_size;
                std::vector<LayerConfig> configs;

                configs.push_back(init);
                handle(configs, shape,args...);

                configs.erase(configs.begin());
                return configs;
            }

            template<typename... Args>
            static Network make(std::vector<double> _inputs, Shape shape, Args... args){

                std::vector<LayerConfig> configs = prepareData(_inputs.size(), shape,args...);

                return Network(configs, _inputs);
            }



    };
}

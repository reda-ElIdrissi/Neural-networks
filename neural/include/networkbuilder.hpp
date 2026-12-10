#pragma once

#include "network.hpp"
#include "layerconfig.hpp"



namespace NEURAL {

    struct Shape{
        unsigned long channels;
        unsigned long width;
        unsigned long  height;

    };

    struct Conv2DSpec{
        unsigned long kernel_size;
        unsigned long padding = 0;
        unsigned long stride = 1;
        unsigned long filters;
        Activation function;
    };

    struct DenseSpec{
        unsigned long size;
        Activation function;
    };

    class NetworkBuilder{

        static unsigned long next_width = 0;
        static unsigned long next_height = 0;
        static unsigned long next_channels = 0;

        template<typename... Args>
        //handles convolution layers
        static void handle(std::vector<LayerConfig>& _configs, Conv2DSpec spec, Args... args){

            Conv2DConfig _connection_config{next_channels, next_width, next_height, spec.filters,spec.kernel_size, spec.kernel_size, spec.padding,padding, spec.stride, spec.stride};
            LayerConfig config{spec.filters, spec.kernel_size*spec.kernel_size*next_channels, next_channels*next_width*next_height, spec.function, CONVOLUTION,_connection_config};
            next_width = (unsigned long) ((next_width + spec.padding*2 - spec.kernel_size) / spec.stride) + 1;
            next_height = (unsigned long) ((next_height + spec.padding*2- spec.kernel_size) / spec.stride) + 1;
            next_channels = spec.filters;
            _configs.push_back(config);
            handle(_configs, args...);


        }

        //handles dense layers
        template<typename... Args>
        static void handle(std::vector<LayerConfig>& _configs, DenseSpec spec, Args... args){

            DenseConfig _connection_config;

            LayerConfig config{spec.size,  _configs.back().output_size , spec.size, spec.function, DENSE,_connection_config};
            _configs.push_back(config);
            handle(_configs, args...);

        }

        static void handle(std::vector<LayerConfig>& _configs){

                return;
        }


        public:
            template<typename... Args>
            static Network make(std::vector<double> _inputs, Shape shape, Args... args){

                next_width = shape.width;
                next_height = shape.height;
                next_channels = shape.channels;

                LayerConfig init;
                init.output_size = _input.size();
                std::vector<LayerConfig> configs;
                configs.push_back(init)
                handle(configs, args...);
                configs.pop_front() // change vecteur en deque d abord!!!!!
                return Network(configs, _inputs);
            }



    };
}

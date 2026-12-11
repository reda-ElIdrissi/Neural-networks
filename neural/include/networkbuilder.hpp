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

    struct AvPool2DSpec{
        unsigned long kernel_size;
        unsigned long padding = 0;
        unsigned long stride = 1;
        Activation function;
    };

    struct DenseSpec{
        unsigned long size;
        Activation function;
    };

    class NetworkBuilder{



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
            static Network make(std::vector<double> _inputs, Shape shape, Args... args){

                LayerConfig init;
                init.output_size = _inputs.size();
                std::vector<LayerConfig> configs;

                configs.push_back(init);
                handle(configs, shape,args...);

                configs.erase(configs.begin());
                return Network(configs, _inputs);
            }



    };
}

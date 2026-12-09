#pragma once

#include "network.hpp"
#include "layerconfig.hpp"



namespace NEURAL {
    class NetworkBuilder{

        static unsigned long next_width = 0;
        static unsigned long next_height = 0;
        static unsigned long next_channels = 0;

        template<typename... Args>
        static void handleConvolution(std::vector<LayerConfig>& _configs, unsigned long padding = 0, unsigned long stride = 1, unsigned long kernel_size, Activation _function, Args... args){

            Conv2DConfig _connection_config{next_channels, next_width, next_height, kernel_size, kernel_size, padding,padding, stride, stride};
            LayerConfig config{1,kernel_size, next_width*next_height, _function, CONVOLUTION,_connection_config};
            next_width = (unsigned long) ((next_width + padding*2-kernel_size)/stride) + 1;
            next_height = (unsigned long) ((next_height + padding*2-kernel_size)/stride) + 1;
            _configs.push_back(config);
            handleLayersConfigs(_configs, args...);


        }


        template<typename... Args>
        static void handleDense(std::vector<LayerConfig>& _configs, Activation _function, unsigned long size){
            DenseConfig _connection_config;
            LayerConfig config{size, _configs.back().output_size, size, _function, DENSE,_connection_config};
            _configs.push_back(config);
            handleLayersConfigs(_configs, args...);
        }


        template<typename... Args>
        static void handleLayersConfigs(std::vector<LayerConfig>& _configs, LayerType type = PLACEHOLDER, Args... args){
            switch(type){
                case CONVOLUTION :
                    handleConvolution(_configs, args...);
                    return;
                case DENSE:
                    handleDense(_configs, args...);
                case PLACEHOLDER:
                    return;
                default : throw std::invalid_argument("Unexpected layer type!!!!!!!!!!!!!!!!!!!!!!");

            }

        }


        public:
            template<typename... Args>
            static Network make(std::vector<double> _inputs, unsigned long width, unsigned long height, unsigned long channels, Args... args){

                next_width = width;
                next_height = height;
                next_channels = channels;
                std::vector<LayerConfig> configs;
                handleLayersConfigs(configs, args...);
                return Network(configs, _inputs);
            }



    };
}

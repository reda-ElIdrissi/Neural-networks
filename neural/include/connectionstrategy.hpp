#pragma once
#include <variant>
#include "micrograd/include/value.hpp"
#include "micrograd/include/graphmanager.hpp"
#include "neural/include/neurone.hpp"

namespace NEURAL {

    //CONFIG
    struct Conv2DConfig{

        unsigned long channels;
        unsigned long WIDTH;
        unsigned long HEIGHT;
        unsigned long filters;


        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;
    };

    struct ConvTranspose2DConfig {
        unsigned long channels;
        unsigned long WIDTH;
        unsigned long HEIGHT;
        unsigned long filters;
        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;
        unsigned long output_padding = 0;

        unsigned long outputWidth() const;
        unsigned long outputHeight() const;
    };

    struct DenseConfig{};

    struct AveragePooling2DConfig{

        unsigned long channels;

        unsigned long WIDTH;
        unsigned long HEIGHT;


        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;

    };






    //Connection strategy
    class ConnectionDense{
        public:
            using Config = DenseConfig;
            void operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones) const;

            void setConfig(Config _config);
    };

    class ConnexionAveragePooling2D{
        unsigned long channels;

        unsigned long WIDTH;
        unsigned long HEIGHT;


        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;

        MICROGRAD::Value padding_value;
        public:
            using Config = AveragePooling2DConfig;
            ConnexionAveragePooling2D(Config config)
                : padding_value(MICROGRAD::GraphManager::getCurrent().newNode(0.0)) {
                setConfig(config);
            }
            void operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones) const;
            void setConfig(Config _config);

    };

    class ConnectionConv2D{
        unsigned long channels;

        unsigned long WIDTH;
        unsigned long HEIGHT;

        unsigned long filters;


        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;

        MICROGRAD::Value padding_value;



        public:
            using Config = Conv2DConfig;

            ConnectionConv2D(Config config) : padding_value(MICROGRAD::GraphManager::getCurrent().newNode(0.0)), channels(config.channels), WIDTH(config.WIDTH), HEIGHT(config.HEIGHT), filters(config.filters),kernel_width(config.kernel_width) ,kernel_height(config.kernel_height) ,padding_height(config.padding_height) ,padding_width(config.padding_width) , stride_width(config.stride_width) , stride_height(config.stride_height) {}
            void operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones) const;
            void setConfig(Config _config);
    };

    class ConnectionConvTranspose2D {
        ConvTranspose2DConfig config;
    public:
        using Config = ConvTranspose2DConfig;
        explicit ConnectionConvTranspose2D(Config cfg) : config(cfg) {}
        void operator()(const std::vector<MICROGRAD::Value>& inputs,
                        std::vector<MICROGRAD::Value>& outputs,
                        const std::vector<Neurone>& neurones) const;
        void setConfig(Config cfg) { config = cfg; }
    };





    using ConnectionStrategy = std::variant<ConnectionDense, ConnectionConv2D, ConnexionAveragePooling2D, ConnectionConvTranspose2D>;
    using ConnectionConfig = std::variant<Conv2DConfig, DenseConfig, AveragePooling2DConfig, ConvTranspose2DConfig>;

}

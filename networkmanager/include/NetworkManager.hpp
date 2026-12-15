#pragma once
#include "neural/include/network.hpp"
#include "training/include/trainer.hpp"
#include "neural/include/networkbuilder.hpp"
#include <string>
#include <vector>
#include "neural/include/layerconfig.hpp"


namespace ML{

    struct ModelData{
        Shape shape;
        unsigned long version;
        unsigned long layer_number;

    };

    class NetworkManager{

        NEURAL::Network model;
        TRAINING::Trainer trainer;
        string manifest_path;

        std::vector<string> model_paths;


        public:
        template<typename... Args>
        NetworkManager(NEURAL::Shape shape,
                    std::vector<double> _inputs,

                    TRAINING::OptimizerStrategy _strat,
                    TRAINING::LossFunction _loss,
                    TRAINING::OptimizerConfig _config,
                    Args... args) : model(NEURAL::NetworkBuilder::make(_inputs, shape, args...)), trainer(model, _strat, _loss, _config) {}

        void train( std::vector<double>& inputs, std::vector<double> expected, unsigned long batch_size = 4, unsigned long epoch = 15 );

        void exportModel();
        void importModel(unsigned long id);
        void importNewModel(string path);

        std::vector<double> predict(std::vector<double> inputs);
    };


}

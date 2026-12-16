#pragma once

#include "neural/include/network.hpp"
#include <vector>
#include "optimizer.hpp"
#include "loss.hpp"
namespace TRAINING{

    using Iter = std::vector<double>::const_iterator;

    class Trainer{
        private:


            unsigned long INPUT_SAMPLE_SIZE = 0;
            //network.getOutputs
            unsigned long EXPECTED_SAMPLE_SIZE = 0;
            Optimizer optimizer;
            Loss loss;
            std::vector<MICROGRAD::Value> expected;
            std::vector<MICROGRAD::Value> inputs;


            void processSample(NEURAL::Network& network, Iter debut_input, Iter fin_input, Iter debut_output, Iter fin_output);
            void processBatch(NEURAL::Network& network, Iter debut_input, Iter fin_input, Iter debut_output, Iter fin_output);

        public:

            Trainer(NEURAL::Network& network, OptimizerStrategy _strat, LossFunction _loss, OptimizerConfig _config)
                : optimizer(_strat, _config), loss(_loss, network.getOutputs(), {}) {}
            void bind(const NEURAL::Network& network) { loss.bind(network.getOutputs()); }
            void train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected, unsigned long batch_size = 4, unsigned long epoch = 10 );

    };
}

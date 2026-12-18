#pragma once

#include "neural/include/network.hpp"
#include <vector>
#include "optimizer.hpp"
#include "loss.hpp"
namespace TRAINING{

    using Iter = std::vector<double>::const_iterator;
    using ValIter = std::vector<MICROGRAD::Value>::const_iterator;

    struct TrainingSnapchot{
        Iter expected_begin;
        Iter expected_end;

        ValIter expected_value_begin;
        ValIter expected_value_end;
       unsigned long EXPECTED_SAMPLE_SIZE;
    };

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

            void setExpected(Iter debut_expected, Iter fin_expected);
            void optimize(NEURAL::Network& network, double norm_coeff = 1);

            void train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected, unsigned long batch_size = 4, unsigned long epoch = 10 );
            void train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected, unsigned long batch_size, unsigned long epoch, MICROGRAD::Value _target, std::vector<TrainingSnapshot> snapshots );

            TrainingSnapchot getTrainingSnapchot() ;

            MICROGRAD::Value getLossOutput(){return loss.getOutput();}
    };
}

#pragma once
#include "micrograd/include/value.hpp"
#include <variant>
 #include <vector>

namespace TRAINING{

    struct SgdConfig{
        double learning_rate;
    };

    class SGD{
        private:
            double learning_rate;
        public:
            using config = SgdConfig;

            SGD(double lr) : learning_rate(lr) {}
            void operator()(const std::vector<MICROGRAD::Value>& parameters, double norm_coeff = 1);
            void setConfig(const config& _config) {learning_rate = _config.learning_rate;}
    };



    using OptimizerStrategy = std::variant<SGD>;
    using OptimizerConfig = std::variant<SgdConfig>;

    class Optimizer {
        private:
            OptimizerStrategy strategy;


        public:
            Optimizer(OptimizerStrategy _strat, OptimizerConfig _config) : strategy(_strat) {setConfig(_config);}

            void step(std::vector<MICROGRAD::Value> parameters, double norm_coeff = 1);
            void zeroGrad();
            void setConfig(OptimizerConfig _config);

    };
}

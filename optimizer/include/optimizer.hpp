#pragma once
#include "micrograd/include/value.hpp"
#include <variant>
 #include <vector>

namespace OPTIMIZER{

    struct SgdConfig{
        double learning_rate;
    };

    class SGD{
        private:
            double learning_rate;
        public:
            using config = SgdConfig;

            SGD(double lr) : learning_rate(lr) {}
            void operator()(const std::vector<MICROGRAD::Value>& parameters);
            void setConfig(const config& _config) {learning_rate = _config.learning_rate;}
    };



    using OptimizerStrategy = std::variant<SGD>;
    using OptimizerConfig = std::variant<SgdConfig>;

    class Optimizer {
        private:
            OptimizerStrategy strategy;


        public:
            Optimizer(OptimizerStrategy _strat) : strategy(_strat) {}

            void step(std::vector<MICROGRAD::Value> parameters);
            void zeroGrad();
            void setConfig(OptimizerConfig _config);
    };
}

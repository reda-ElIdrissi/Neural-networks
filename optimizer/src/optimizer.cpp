#include "include/optimizer.hpp"
#include "micrograd/include/graphmanager.hpp"

namespace OPTIMIZER{

    void SGD::operator()(const std::vector<MICROGRAD::Value>& parameters){
        for(auto& x : parameters){
            x(x.getData()-learning_rate*x.getGradient());
        }

    }

    void Optimizer::step(std::vector<MICROGRAD::Value> parameters){
        std::visit(
            [&](auto& strat){strat(parameters);}, strategy
        );

    }

    void Optimizer::zeroGrad(){
        MICROGRAD::GraphManager::getCurrent().clearAllGrad();
    }

    void Optimizer::setConfig(OptimizerConfig config){
        std::visit([&config](auto& _strat){
            using _strategy = std::decay_t<decltype(_strat)>;
            using _config = typename _strategy::config;

            if (const auto* settings = std::get_if<_config>(&config)) {
                       _strat.setConfig(*settings);
                   } else {
                       throw std::invalid_argument("Config does not match the active optimizer");
                   }
        }, strategy);
    }
}

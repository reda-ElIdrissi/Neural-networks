#pragma once
#include <vector>
#include "neurone.hpp"
#include <variant>
#include "connectionstrategy.hpp"

namespace NEURAL{







    class Layer{
        private:

            std::vector<Neurone> neurones;
            Activation activation_strategy;
            std::vector<MICROGRAD::Value> outputs;
            ConnectionStrategy connection_strat;
            unsigned long WIDTH ;
            unsigned long HEIGHT;
        public:
            Layer(Layer&& other) noexcept
                    : neurones(std::move(other.neurones)),
                      activation_strategy(std::move(other.activation_strategy)),
                      outputs(std::move(other.outputs)),
                      connection_strat(std::move(other.connection_strat)),
                      WIDTH(other.WIDTH),
                      HEIGHT(other.HEIGHT)
                {}


            //                  nombre de poid |        nombre de neurone
            Layer(unsigned long input_size, unsigned long layer_size , Activation strategy, ConnectionStrategy strat, double ratio);
            //iterate on each neurone avec neurone(outputs)

            void connect(const std::vector<MICROGRAD::Value>& inputs);

            const std::vector<MICROGRAD::Value>& getOutputs() const;

            inline unsigned long getOutputSize() const { return outputs.size(); }



            std::vector<MICROGRAD::Value> parameters();
    };




}

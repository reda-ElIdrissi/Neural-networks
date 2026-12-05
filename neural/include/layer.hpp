#pragma once
#include <vector>
#include "neurone.hpp"
#include <variant>
#include "connectionstrategy.hpp"

namespace NEURAL{





    class tanhActivFunc{
        public:
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    class GeLUActivFunc{
        public:
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    using Activation = std::variant<tanhActivFunc, GeLUActivFunc>;

    class Layer{
        private:
            
            std::vector<Neurone> neurones;
            Activation activation_strategy;
            std::vector<MICROGRAD::Value> outputs;
            ConnectionStrategy connection_strat;
            unsigned long WIDTH ;
            unsigned long HEIGHT;
        public:


            //                  nombre de poid |        nombre de neurone
            Layer(unsigned long input_size, unsigned long output_size , Activation strategy, double ratio);
            //iterate on each neurone avec neurone(outputs)

            void connect(const std::vector<MICROGRAD::Value>& inputs);

            const std::vector<MICROGRAD::Value>& getOutputs() const;

            inline unsigned long getOutputSize() const { return outputs.size(); }



            std::vector<MICROGRAD::Value> parameters();
    };

    inline  MICROGRAD::Value tanhActivFunc::operator()(const MICROGRAD::Value& rhs) const{
        return rhs.tanh();
    }

    inline  MICROGRAD::Value GeLUActivFunc::operator()(const MICROGRAD::Value& rhs) const{
        return rhs.GeLU();
    }


}

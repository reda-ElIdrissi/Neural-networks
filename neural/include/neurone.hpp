#pragma once
#include <vector>
#include "micrograd/include/value.hpp"
namespace NEURAL{
    class Neurone{
        private:

            std::vector<MICROGRAD::Value> poids;
            MICROGRAD::Value biais;


        public:

            Neurone(unsigned long input_size, unsigned long output_size);

            MICROGRAD::Value operator()(const std::vector<MICROGRAD::Value>& inputs) const;

            const std::vector<MICROGRAD::Value>& weights() const { return poids; }
            MICROGRAD::Value bias() const { return biais; }
            std::vector<MICROGRAD::Value> parameters();

    };
}

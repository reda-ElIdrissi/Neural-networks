#pragma once
#include "micrograd/include/graphmanager.hpp"
#include "micrograd/include/value.hpp"
#include <variant>
namespace LOSS_FUNCTION{

    class MSE{
        public:
            MICROGRAD::Value operator()(
                                    const std::vector<MICROGRAD::Value>& outputs,
                                    const std::vector<MICROGRAD::Value>& expected
                                    );
    };

    using LossFunction = std::variant<MSE>;

    class Loss{
        private:
            LossFunction loss;
            MICROGRAD::Value output;
        public:
            inline Loss(LossFunction _loss,
                        const std::vector<MICROGRAD::Value>& outputs,
                        const std::vector<MICROGRAD::Value>& expected
                        ) : loss(_loss), output(
                                                std::visit( [&](auto& strategy){return strategy(outputs, expected);}
                                                    , loss)
                                                ) {}

            MICROGRAD::Value getOutput();



    };


}

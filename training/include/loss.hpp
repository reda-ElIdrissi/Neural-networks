#pragma once
#include "micrograd/include/graphmanager.hpp"
#include "micrograd/include/value.hpp"
#include <variant>
#include <vector>
namespace TRAINING{
    using Iter = std::vector<double>::const_iterator;
    using ValIter = std::vector<MICROGRAD::Value>::const_iterator;
    struct ExpectedRef{
        ValIter expected_value_begin;
        ValIter expected_value_end;
    };
    class MSE{
        public:
            MICROGRAD::Value operator()(
                                    const std::vector<MICROGRAD::Value>& outputs,
                                    const std::vector<MICROGRAD::Value>& expected
                                    );
    };

    class CrossEntropy{
        public:
            MICROGRAD::Value operator()(
                const std::vector<MICROGRAD::Value>& outputs,
                const std::vector<MICROGRAD::Value>& expected
            );
    };

    using LossFunction = std::variant<MSE, CrossEntropy>;

    class Loss{
        private:

            LossFunction loss;
            std::vector<MICROGRAD::Value> expected;
            MICROGRAD::Value output;

            std::vector<MICROGRAD::Value> buildExpected(const std::vector<double>& _expected, unsigned long size);

        public:
            inline Loss(LossFunction _loss,
                        const std::vector<MICROGRAD::Value>& outputs,
                        const std::vector<double>& _expected
                        ) : loss(_loss), expected(buildExpected(_expected, outputs.size())),output(
                                                std::visit( [&](auto& strategy){return strategy(outputs, expected);}
                                                    , loss)
                                                ) { }

            void setExpected(Iter debut_expected, Iter fin_expected);

            void bind(const std::vector<MICROGRAD::Value>& outputs) {
                *this = Loss(loss, outputs, {});
            }

            void constructNewLoss();

            ExpectedRef getExpectedRef() const {
                return ExpectedRef{expected.begin(), expected.end()};
            }

            MICROGRAD::Value getOutput() const;



    };


}

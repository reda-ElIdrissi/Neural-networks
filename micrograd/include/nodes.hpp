#pragma once
#include <variant>
#include <cmath>
#include "normal.hpp"
namespace MICROGRAD {

    struct ValueNode;

    class GeLUBackwardPropStrategy{
        public:
            GeLUBackwardPropStrategy() {}
            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);

    };

    class ExpBackwardPropStrategy{
      public:
          ExpBackwardPropStrategy() {}
          void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);
    };

    class LnBackwardPropStrategy{
        public:
            LnBackwardPropStrategy() = default;
            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);

    };

    class tanhBackwardPropStrategy{
      public:
          tanhBackwardPropStrategy() {}
          void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);
    };
    class AddBackwardPropStrategy {
        public:
            AddBackwardPropStrategy() {}
            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);

    };

    class MultBackwardPropStrategy{
        public:
            MultBackwardPropStrategy() {}
            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);
    };

    class SubBackwardPropStrategy{
      public :

          SubBackwardPropStrategy() {}

          void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);
    };

    class UnarySubBackwardPropStrategy{
      public :

          UnarySubBackwardPropStrategy() {}

          void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);
    };

    class DivBackwardPropStrategy{
        public:

            DivBackwardPropStrategy() {}

            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val);
    };

    struct ValueNode {

        double data;

        char op = '\0';
        double grad = 0;
        int left_child = -1;
        int right_child = -1;

        std::variant<AddBackwardPropStrategy,
                    MultBackwardPropStrategy,
                    SubBackwardPropStrategy,
                    DivBackwardPropStrategy,
                    tanhBackwardPropStrategy,
                    GeLUBackwardPropStrategy,
                    ExpBackwardPropStrategy,
                    LnBackwardPropStrategy,
                    UnarySubBackwardPropStrategy> strategy;

        //clear = false => noeud persistent + feuille
        bool clear = true;

    };

    inline void AddBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += val.grad;
        r_val.grad += val.grad;
    }

    inline void ExpBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        r_val.grad += val.grad*val.data;
    }

    inline void LnBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        r_val.grad += val.grad/r_val.data;
    }


    inline void tanhBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {

        r_val.grad += val.grad*(1-val.data*val.data);
    }

    inline void GeLUBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        constexpr double inv_sqrt2 = 0.70710678118654752440;
        constexpr double inv_sqrtpi = 0.564189583547756286948079451560772586;
        r_val.grad += val.grad*(normal_cdf(r_val.data) + r_val.data*std::exp(-r_val.data*r_val.data/2)*(inv_sqrtpi*inv_sqrt2));
    }

    inline void MultBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += r_val.data*val.grad;
        r_val.grad += l_val.data*val.grad;
    }

    inline void SubBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += val.grad;
        r_val.grad -= val.grad;
    }

    inline void UnarySubBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {

        r_val.grad -= val.grad;
    }

    inline void DivBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += val.grad/r_val.data;
        r_val.grad -= l_val.data*val.grad/(r_val.data*r_val.data);
    }

}

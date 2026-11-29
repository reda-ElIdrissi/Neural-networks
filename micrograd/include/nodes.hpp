#pragma once
#include <variant>

namespace MICROGRAD {
    struct ValueNode;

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
                    DivBackwardPropStrategy> strategy;

        //clear = false => noeud persistent + feuille
        bool clear = true;

    };

    inline void AddBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += val.grad;
        r_val.grad += val.grad;
    }

    inline void MultBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += r_val.data*val.grad;
        r_val.grad += l_val.data*val.grad;
    }

    inline void SubBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += val.grad;
        r_val.grad -= val.grad;
    }

    inline void DivBackwardPropStrategy::operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
        l_val.grad += val.grad/r_val.data;
        r_val.grad -= l_val.data*val.grad/(r_val.data*r_val.data);
    }

}

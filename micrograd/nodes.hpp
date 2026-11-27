

namespace MICROGRAD {
    struct ValueNode {

        float data;

        char op = '\0';
        float grad;
        int left_child = -1;
        int right_child = -1;
        std::variant<AddBackwardPropStrategy,
                    MultBackwardPropStrategy> strategy;

    };

    class AddBackwardPropStrategy {
        public:
            AddBackwardPropStrategy() {}
            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
                l_val.grad += val.grad;
                r_val.grad += val.grad;
            }

    };

    class MultBackwardPropStrategy{
        public:
            MultBackwardPropStrategy() {}
            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
                l_val.grad += r_val.data*val.grad;
                r_val.grad += l_val.data*val.grad;
            }
    };

    class SubBackwardPropStrategy{
      public :

          SubBackwardPropStrategy() {}

          void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
              l_val.grad += val.grad;
              r_val.grad += -val.grad;
          }
    };

    class DivBackwardPropStrategy{
        public:

            DivBackwardPropStrategy() {}

            void operator()(ValueNode& l_val, ValueNode& r_val, ValueNode& val) {
                l_val.grad += val.grad/r_val.data;
                r_val.grad += l_val.data*val.grad/(r_val.data*r_val.data);
            }
    }

}

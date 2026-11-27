

#include <vector>
#include "strategies.hpp"

namespace MICROGRAD {

    struct ValueNode {

        float data;

        char op = '\0';

    };

    struct GradNode{

        float grad;
        int left_child = -1;
        int right_child = -1;
        std::variant<AddBackwardPropStrategy,
                    MultBackwardPropStrategy> strategy;
    };

    class Value {


        private:

            unsigned int id;


        public:
            Value(int _id) : id(_id) {}

            inline getId(){return id;}

            Value operator+(const Value& rhs){
                return GraphManager.getCurrent().add(*this, rhs);
            }

            Value operator-(const Value& rhs){
                return GraphManager.getCurrent().sub(*this, rhs);
            }


            Value operator*(const Value& rhs){
                return GraphManager.getCurrent().mult(*this, rhs);
            }

            Value operator/(const Value& rhs){
                return GraphManager.getCurrent().div(*this, rhs);
            }

    };
}

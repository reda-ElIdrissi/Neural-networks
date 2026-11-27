
#include <vector>

#include "nodes.hpp"

namespace MICROGRAD {

    class Value;

    class GraphManager{
        private:

            static GraphManager* graph;
            std::vector<ValueNode> value_nodes;

            //a implementer
            int target id = -1;


            GraphManager() : value_nodes() {}

            ValueNode& operator[](int id){
                return value_nodes[id];
            }


        public:


            static GraphManager& getCurrent();

            void backPropagate();

            Value newNode(float _data);

            void setTarget(Value& val);

            Value add(Value lhs,Value rhs);

            Value sub(Value lhs,Value rhs);



            Value mult(Value lhs,Value rhs);

            Value div(Value lhs,Value rhs);



    };
}

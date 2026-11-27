
#include <vector>

#include "nodes.hpp"

namespace MICROGRAD {

    class Value;

    class GraphManager{
        private:

            static GraphManager* graph;
            std::vector<ValueNode> value_nodes;


            GraphManager() : value_nodes() {}


        public:


            static GraphManager& getCurrent();

            void backPropagate();

            Value newNode(float _data);

            Value add(Value lhs,Value rhs);

            Value sub(Value lhs,Value rhs);



            Value mult(Value lhs,Value rhs);

            Value div(Value lhs,Value rhs);

            ValueNode& operator[](int id){
                return value_nodes[id];
            }

    };
}

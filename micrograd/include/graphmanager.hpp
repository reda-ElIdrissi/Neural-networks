#pragma once
#include <vector>
#include <stdexcept>
#include "nodes.hpp"

namespace MICROGRAD {

    class Value;

    class GraphManager{
        private:

            static GraphManager* graph;

            std::vector<ValueNode> value_nodes;

            int target = -1;


            GraphManager() : value_nodes() {}

            ValueNode& operator[](int id){
                return value_nodes[id];
            }

            inline double parse(double lhs ,char _expr, double rhs){
                switch (_expr){
                    case '+': return lhs + rhs;
                    case '-': return lhs - rhs;
                    case '*': return lhs * rhs;
                    case '/': return lhs / rhs;
                    default : throw std::invalid_argument( "received negative value" );
                              break;

                }

            }

            friend class Value;

        public:

            void clearAllGrad();
            void clearNonPersistentGad();
            void clearAllData();
            void clearAll();

            inline unsigned long size(){return value_nodes.size();}

            static GraphManager& getCurrent();

            void backPropagate();

            void forward();

            void forward(const Value& _val);

            Value newNode(double _data);

            void setTarget(Value& val);

            Value add(Value lhs,Value rhs);

            Value sub(Value lhs,Value rhs);



            Value mult(Value lhs,Value rhs);

            Value div(Value lhs,Value rhs);



    };
}

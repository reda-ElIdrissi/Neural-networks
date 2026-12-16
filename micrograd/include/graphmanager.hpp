#pragma once
#include <vector>
#include <stdexcept>
#include "nodes.hpp"
#include "normal.hpp"
#include <cmath>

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
                    case 'm': return -rhs;
                    case '*': return lhs * rhs;
                    case '/': return lhs / rhs;
                    case 't': return std::tanh(rhs);
                    case 'g': return normal_cdf(rhs)*rhs;
                    case 'e': return std::exp(rhs);
                    case 'l': return std::log(rhs);
                    default : throw std::invalid_argument( "received negative value!!!!!!!!!" );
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

            void forwardRange(const Value& beg, const Value& end);

            void forward(const Value& _val);

            void ForwardTo(const Value& _val);

            Value newNode(double _data);

            void setTarget(const Value& val);

            Value add( const Value lhs,const Value rhs);

            Value sub( const Value lhs,const Value rhs);

            Value unarySub(const Value rhs);

            Value tanh( const Value rhs );

            Value GeLU( const Value rhs );

            Value Exp(const Value rhs);

            Value Ln(const Value rhs);

            Value mult( const Value lhs,const Value rhs);

            Value div(const Value lhs,const Value rhs);



    };
}

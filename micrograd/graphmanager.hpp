
#include <vector>
#include "value.hpp"

namespace MICROGRAD {

    class GraphManager{
        private:

            static GraphManager* graph;
            std::vector<ValueNode> value_nodes;
            std::vector<GradNode> grad_nodes;

            GraphManager() : value_nodes(), grad_nodes() {}


        public:


            static GraphManager& getCurrent() {
                if (!graph) { graph = new GraphManager();}

                return *graph;

            }

            void backPropagate(){
                grad_nodes.back().grad = 1;
                std::vector<int> nextIds{grad_nodes.size()};
                while(nextIds){
                    GradNode& last = grad_nodes[nextIds.back()];
                    if (last.left_child!=-1){
                        nextIds.push_back(last.left_child);
                    }
                    if (last.right_child!=-1){
                        nextIds.push_back(last.right_child);
                    }


                    last.strategy();
                    nextIds.pop_back();
                }
            }

            Value newNode(float _data){
                value_nodes.push_back(ValueNode{_data});
                return Value(value_nodes.size()-1);
            }

            Value add(Value lhs,Value rhs){
                int l_id = lhs.getId();
                int r_id = rhs.getId();

                unsigned int out_id = value_nodes.size();

                value_nodes.push_back(ValueNode{value_nodes[l_id] + value_nodes[r_id],'+'});
                grad_nodes.push_back(GradNode{0, l_id, r_id});
                GradNode& output_grad = grad_nodes[out_id]
                grad_nodes[l_id].strategy = AddBackwardPropStrategy(output_grad)
                return Value(out_id);
            }

            Value sub(Value lhs,Value rhs){
                int l_id = lhs.getId();
                int r_id = rhs.getId();

                value_nodes.push_back(ValueNode{value_nodes[l_id] - value_nodes[r_id], l_id, r_id, '-'});
                return Value(value_nodes.size());
            }



            Value mult(Value lhs,Value rhs){
                int l_id = lhs.getId();
                int r_id = rhs.getId();

                value_nodes.push_back(ValueNode{value_nodes[l_id] * value_nodes[r_id], l_id, r_id, '*'});
                return Value(value_nodes.size());
            }

            Value div(Value lhs,Value rhs){
                int l_id = lhs.getId();
                int r_id = rhs.getId();

                value_nodes.push_back(ValueNode{value_nodes[l_id] / value_nodes[r_id], l_id, r_id, '/'});
                return Value(value_nodes.size());
            }

    };
}

#include <algorithm>
#include <deque>

#include "value.hpp"

namespace MICROGRAD {

    GraphManager* GraphManager::graph = nullptr;

    GraphManager& GraphManager::getCurrent() {
        if (!graph) { graph = new GraphManager();}

        return *graph;
    }

    void GraphManager::backPropagate(){
        value_nodes.back().grad = 1;
        std::deque<int> next_ids;
        std::vector<int> visited_ids;
        ValueNode* last = &value_nodes.back();

        do{

            int l_id = last->left_child;
            int r_id = last->right_child;

            if (l_id!=-1 && std::find(visited_ids.begin(), visited_ids.end(), l_id) == visited_ids.end()){
                next_ids.push_back(l_id);
            }

            if (std::find(visited_ids.begin(), visited_ids.end(), r_id) == visited_ids.end() &&  r_id!=-1){
                next_ids.push_back(r_id);
            }
            if(l_id!=-1 || r_id!=-1){
                std::visit([&](auto& strategy) {
                    strategy(value_nodes[l_id!=-1?l_id:0], value_nodes[r_id!=-1?r_id:0], *last);
                }, last->strategy);
            }


            last = &value_nodes[next_ids.back()];
            visited_ids.push_back(next_ids.back());
            next_ids.pop_back();

        }while(next_ids.size());
    }

    Value GraphManager::newNode(float _data){
        value_nodes.push_back(ValueNode{_data});

        return Value(value_nodes.size()-1);
    }



    Value GraphManager::add(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data + value_nodes[r_id].data,'+', 0, l_id, r_id, AddBackwardPropStrategy{}});
        return Value(out_id);
    }

    Value GraphManager::sub(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data - value_nodes[r_id].data,'-', 0, l_id, r_id, SubBackwardPropStrategy{}});
        return Value(out_id);
    }



    Value GraphManager::mult(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data * value_nodes[r_id].data,'*', 0, l_id, r_id, MultBackwardPropStrategy{}});
        return Value(out_id);
    }

    Value GraphManager::div(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data / value_nodes[r_id].data,'/', 0, l_id, r_id, DivBackwardPropStrategy{}});
        return Value(out_id);
    }


}

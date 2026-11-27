

#include "value.hpp"

namespace MICROGRAD {

    GraphManager* GraphManager::graph = nullptr;

    GraphManager& GraphManager::getCurrent() {
        if (!graph) { graph = new GraphManager();}

        return *graph;
    }

    void GraphManager::setTarget(Value& val){
        target = val.id;
    }

    void GraphManager::backPropagate(){

        int _size = value_nodes.size();

        if(!_size) return;

        if (target == -1) target = _size - 1;

        value_nodes.back().grad = 1;

        std::vector<int> next_id{_size-1};

        for(int i = target; i >0; i--){


            auto it = std::find(next_ids.begin(), next_ids.end(), i);

            if(it == next_ids.end()) continue;

            next_ids.erase(it);

            ValueNode& current_node = value_nodes[i];

            int l_id = current_node.left_child;
            int r_id = current_node.right_child;

            if(l_id != -1) next_id.push_back(l_id);
            if(r_id != -1) next_id.push_back(r_id);


            if(l_id!=-1 || r_id!=-1){
                std::visit([&](auto& strategy) {
                    strategy(value_nodes[l_id!=-1?l_id:0], value_nodes[r_id!=-1?r_id:0], current_node);
                }, current_node.strategy);
            }


        }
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

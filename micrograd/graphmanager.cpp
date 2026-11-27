#include "graphmanager.hpp"

namespace MICROGRAD {

    static GraphManager& GraphManager::getCurrent() {
        if (!graph) { graph = new GraphManager();}

        return *graph;
    }

    void GraphManager::backPropagate(){
        value_nodes.back().grad = 1;
        std::deque<int> next_ids;
        std::vector<int> visited_ids;
        ValueNode& last = value_nodes.back();
        while(nextIds.size()){


            if (last.left_child!=-1){
                next_ids.push_back(last.left_child);
            }
            if (last.right_child!=-1){
                next_ids.push_back(last.right_child);
            }


            last.strategy((*this), last);
            last = value_nodes[nextIds.back()];
            next_ids.pop_back();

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


        value_nodes.push_back(ValueNode node{value_nodes[l_id] + value_nodes[r_id],'+', 0, l_id, r_id, AddBackwardPropStrategy});
        return Value(out_id);
    }

    Value GraphManager::sub(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode node{value_nodes[l_id] - value_nodes[r_id],'-', 0, l_id, r_id, SubBackwardPropStrategy});
        return Value(out_id);
    }



    Value GraphManager::mult(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode node{value_nodes[l_id] * value_nodes[r_id],'*', 0, l_id, r_id, MultBackwardPropStrategy});
        return Value(out_id);
    }

    Value GraphManager::div(Value lhs,Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode node{value_nodes[l_id] / value_nodes[r_id],'/', 0, l_id, r_id, DivBackwardPropStrategy});
        return Value(out_id);
    }


}

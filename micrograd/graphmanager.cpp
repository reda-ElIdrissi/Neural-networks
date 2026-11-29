
#include <algorithm>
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

    void GraphManager::resetChildrenGrad(ValueNode* l_node, ValueNode* r_node){
        if(l_node!=nullptr && (l_node->clear ||clearWeightGrad) && !l_node->was_cleared){
            l_node->grad = 0;
            l_node->was_cleared = true;
        }

        if(r_node!=nullptr && (r_node->clear ||clearWeightGrad) && !r_node->was_cleared){
            r_node->grad = 0;
            r_node->was_cleared = true;
        }
    }

    void GraphManager::backPropagate(){
        bool target_not_defined = false;

        int _size = value_nodes.size();

        if(!_size) return;

        if (target == -1) {target_not_defined = true;target = _size - 1;}

        value_nodes[target].grad = 1;



        for(int i = target; i > 0; i--){




            ValueNode& current_node = value_nodes[i];

            
            //dead end or doesnt contribute to the gradient
            if(current_node.grad==0) continue;

            int l_id = current_node.left_child;
            int r_id = current_node.right_child;

            //new

            ValueNode* l_node = l_id!=-1?&value_nodes[l_id] : nullptr;
            ValueNode* r_node =  r_id!=-1?&value_nodes[r_id] : nullptr;





            //plusieurs backward pass = il faut reset les Value non weight
            if(pass_number > 0 ){
                resetChildrenGrad(l_node, r_node);
            }


            if(l_id!=-1 || r_id!=-1){
                std::visit([&](auto& strategy) {
                    strategy(l_node!=nullptr?*l_node:value_nodes[0], r_node!=nullptr?*r_node:value_nodes[0], current_node);
                }, current_node.strategy);
            }


        }
        if(target_not_defined) target = -1;
        pass_number++;
    }

    void GraphManager::forward(Value& _val){

        unsigned long start_id = _val.id;
        unsigned long end_id = value_nodes.size()-1;

        for(unsigned long i = start_id+1; i <= end_id; i++){
            ValueNode& current_node = value_nodes[i];

            current_node.was_cleared = false;

            if(current_node.left_child!=-1 ||current_node.right_child!=-1)
            current_node.data = parse(current_node.left_child!=-1?value_nodes[current_node.left_child].data:0, current_node.op, current_node.right_child!=-1?value_nodes[current_node.right_child].data:0);
        }
    }

    void GraphManager::clearAllGrad(){
        for(unsigned long i = 0; i < value_nodes.size();i++){
            value_nodes[i].grad = 0;
        }
    }

    void GraphManager::forward(){
        forward(value_nodes[0]);
    }

    Value GraphManager::newNode(double _data){
        value_nodes.push_back(ValueNode{_data});

        return Value(value_nodes.size()-1);
    }

    void GraphManager::clearAllData(){
        for(unsigned long i = 0; i < value_nodes.size();i++){
            value_nodes[i].data = 0;
        }
    }

    void GraphManager::clearAll(){
        for(unsigned long i = 0; i < value_nodes.size();i++){
            value_nodes[i].grad = 0;
            value_nodes[i].data = 0;
        }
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

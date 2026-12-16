#include <variant>
#include "value.hpp"
#include "graphmanager.hpp"


namespace MICROGRAD {

    GraphManager* GraphManager::graph = nullptr;

    GraphManager& GraphManager::getCurrent() {
        if (!graph) { graph = new GraphManager();}

        return *graph;
    }

    void GraphManager::setTarget(const Value& val){
        target = val.id;
    }

    void GraphManager::clearNonPersistentGad(){
        for(auto& x : value_nodes){
            if(x.clear) x.grad = 0;
        }
    }


    void GraphManager::backPropagate(){
        bool target_not_defined = false;

        int _size = value_nodes.size();

        if(!_size) return;

        if (target == -1) {target_not_defined = true;target = _size - 1;}

        value_nodes[target].grad = value_nodes[target].clear?1:value_nodes[target].grad+1;



        for(int i = target; i > 0; i--){




            ValueNode& current_node = value_nodes[i];


            //dead end or doesnt contribute to the gradient
            if(current_node.grad==0) continue;

            int l_id = current_node.left_child;
            int r_id = current_node.right_child;



            ValueNode* l_node = l_id!=-1?&value_nodes[l_id] : nullptr;
            ValueNode* r_node =  r_id!=-1?&value_nodes[r_id] : nullptr;








            if(l_id!=-1 || r_id!=-1){
                std::visit([&](auto& strategy) {
                    strategy(l_node!=nullptr?*l_node:value_nodes[0], r_node!=nullptr?*r_node:value_nodes[0], current_node);
                }, current_node.strategy);
            }


        }
        if(target_not_defined) target = -1;

    }

    void GraphManager::forwardRange(const Value& beg, const Value& end){
        if(!value_nodes.size()) return;

        unsigned long start_id = beg.id;
        unsigned long end_id = end.id;

        unsigned long start_id = _val.id;
        unsigned long end_id = value_nodes.size()-1;

        for(unsigned long i = start_id; i <= end_id; i++){
            ValueNode& current_node = value_nodes[i];



            if(current_node.left_child!=-1 ||current_node.right_child!=-1)
            current_node.data = parse(current_node.left_child!=-1?value_nodes[current_node.left_child].data:0, current_node.op, current_node.right_child!=-1?value_nodes[current_node.right_child].data:0);
        }
    }


    //forwardFrom
    void GraphManager::forward(const Value& _val){
        if(!value_nodes.size()) return;

        unsigned long start_id = _val.id;
        unsigned long end_id = value_nodes.size()-1;

        for(unsigned long i = start_id; i <= end_id; i++){
            ValueNode& current_node = value_nodes[i];



            if(current_node.left_child!=-1 ||current_node.right_child!=-1)
            current_node.data = parse(current_node.left_child!=-1?value_nodes[current_node.left_child].data:0, current_node.op, current_node.right_child!=-1?value_nodes[current_node.right_child].data:0);
        }
    }

    void GraphManager::ForwardTo(const Value& _val){
        if(!value_nodes.size()) return;

        unsigned long start_id = 0;
        unsigned long end_id =  _val.id;

        for(unsigned long i = start_id; i <= end_id; i++){
            ValueNode& current_node = value_nodes[i];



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
        forward(Value{0});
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



    Value GraphManager::add(const Value lhs,const Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data + value_nodes[r_id].data,'+', 0, l_id, r_id, AddBackwardPropStrategy{}});
        return Value(out_id);
    }

    Value GraphManager::sub(const Value lhs,const Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data - value_nodes[r_id].data,'-', 0, l_id, r_id, SubBackwardPropStrategy{}});
        return Value(out_id);
    }



    Value GraphManager::mult(const Value lhs,const Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data * value_nodes[r_id].data,'*', 0, l_id, r_id, MultBackwardPropStrategy{}});
        return Value(out_id);
    }

    Value GraphManager::div(const Value lhs,const Value rhs){
        int l_id = lhs.getId();
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{value_nodes[l_id].data / value_nodes[r_id].data,'/', 0, l_id, r_id, DivBackwardPropStrategy{}});
        return Value(out_id);
    }

    Value GraphManager::tanh( const Value rhs){
        int l_id = -1;
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{std::tanh(value_nodes[r_id].data) ,'t', 0, l_id, r_id, tanhBackwardPropStrategy{}});

        return Value(out_id);

    }

    Value GraphManager::unarySub(const Value rhs){
        int l_id = -1;
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{-value_nodes[r_id].data ,'m', 0, l_id, r_id, tanhBackwardPropStrategy{}});

        return Value(out_id);
    }

    Value GraphManager::Exp( const Value rhs){
        int l_id = -1;
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{std::exp(value_nodes[r_id].data) ,'e', 0, l_id, r_id, ExpBackwardPropStrategy{}});

        return Value(out_id);

    }

    Value GraphManager::Ln(const Value rhs){
        int l_id = -1;
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{std::log(value_nodes[r_id].data) ,'l', 0, l_id, r_id, LnBackwardPropStrategy{}});

        return Value(out_id);
    }

    Value GraphManager::GeLU( const Value rhs ){
        int l_id = -1;
        int r_id = rhs.getId();

        unsigned int out_id = value_nodes.size();


        value_nodes.push_back(ValueNode{normal_cdf(value_nodes[r_id].data)*value_nodes[r_id].data ,'g', 0, l_id, r_id, GeLUBackwardPropStrategy{}});

        return Value(out_id);
    }


}

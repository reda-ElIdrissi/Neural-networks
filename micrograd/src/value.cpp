#include "value.hpp"
#include "graphmanager.hpp"


namespace MICROGRAD {



    Value Value::operator+(const Value& rhs){
        return GraphManager::getCurrent().add(*this, rhs);
    }

    Value Value::operator-(const Value& rhs){
        return GraphManager::getCurrent().sub(*this, rhs);
    }


    Value Value::operator*(const Value& rhs){
        return GraphManager::getCurrent().mult(*this, rhs);
    }

    Value Value::operator/(const Value& rhs){
        return GraphManager::getCurrent().div(*this, rhs);
    }

    void Value::operator()(double _val){

        GraphManager::getCurrent()[id].data = _val;
    }

    void Value::keepGrad(const bool& _clear){
        ValueNode& value_node = GraphManager::getCurrent()[id];
        if(value_node.left_child == -1 && value_node.right_child == -1)
        value_node.clear = !_clear;
    }

    double Value::getGradient(){
        return GraphManager::getCurrent()[id].grad;
    }

    double Value::getData(){
        return GraphManager::getCurrent()[id].data;
    }

}

#include "value.hpp"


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
        GraphManager::getCurrent()[id].clear = !_clear;
    }

    double Value::getGradient(){
        return GraphManager::getCurrent()[id].grad;
    }

    double Value::getData(){
        return GraphManager::getCurrent()[id].data;
    }

}

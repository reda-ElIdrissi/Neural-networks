#include "value.hpp"
#include "graphmanager.hpp"


namespace MICROGRAD {



    Value Value::operator+(const Value& rhs) const{
        if(this.id==-1){return rhs;}
        return GraphManager::getCurrent().add(*this, rhs);
    }

    Value Value::operator-(const Value& rhs) const{
        if(this.id==-1){return -rhs;}
        return GraphManager::getCurrent().sub(*this, rhs);
    }

    Value Value::operator-() const{
        return GraphManager::getCurrent().unarySub(*this);
    }


    Value Value::operator*(const Value& rhs) const{
        return GraphManager::getCurrent().mult(*this, rhs);
    }

    Value Value::operator/(const Value& rhs) const{
        return GraphManager::getCurrent().div(*this, rhs);
    }

     Value Value::tanh() const{
         return GraphManager::getCurrent().tanh(*this);
     }

     Value Value::GeLU() const{
         return GraphManager::getCurrent().GeLU(*this);
     }

     Value Value::Exp() const{
         return GraphManager::getCurrent().Exp(*this);
     }

     Value Value::ln() const{
         return GraphManager::getCurrent().Ln(*this);
     }

    void Value::operator()(double _val) const{

        GraphManager::getCurrent()[id].data = _val;
    }


    void Value::keepGrad(const bool& _clear) const{
        ValueNode& value_node = GraphManager::getCurrent()[id];
        if(value_node.left_child == -1 && value_node.right_child == -1)
        value_node.clear = !_clear;
    }

    double Value::getGradient() const{
        return GraphManager::getCurrent()[id].grad;
    }

    double Value::getData() const{
        return GraphManager::getCurrent()[id].data;
    }

}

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

}

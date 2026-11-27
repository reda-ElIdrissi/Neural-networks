

#include <vector>
#include "graphmanager.hpp"
namespace MICROGRAD {


    class Value {

        friend class GraphManager;

        private:

            int id;

            Value(int _id) : id(_id) {}

        public:


            inline int getId() const{return id;}

            Value operator+(const Value& rhs);

            Value operator-(const Value& rhs);


            Value operator*(const Value& rhs);

            Value operator/(const Value& rhs);

    };
}

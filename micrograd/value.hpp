

#include <vector>
#include "strategies.hpp"
#include "graphmanager.hpp"
namespace MICROGRAD {


    class Value {


        private:

            int id;


        public:
            Value(int _id) : id(_id) {}

            inline int getId(){return id;}

            Value operator+(const Value& rhs);

            Value operator-(const Value& rhs);


            Value operator*(const Value& rhs);

            Value operator/(const Value& rhs);

    };
}



#include <vector>
#include "graphmanager.hpp"
namespace MICROGRAD {


    class Value {

        friend class GraphManager;

        private:

            long id;

            Value(long _id) : id(_id) {}

        public:


            inline int getId() const{return id;}

            Value operator+(const Value& rhs);

            Value operator-(const Value& rhs);


            Value operator*(const Value& rhs);

            Value operator/(const Value& rhs);

            void operator()(double _val);

            void keepGrad(const bool& _clear);

            double getGradient();

            double getData();



    };
}

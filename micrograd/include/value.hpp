#pragma once

namespace MICROGRAD {


    class Value {

        friend class GraphManager;

        private:

            long id;

            Value(long _id) : id(_id) {}

        public:

            Value() : id(-1) {}
            inline int getId() const{return id;}

            Value operator+(const Value& rhs ) const;

            Value operator-(const Value& rhs) const;

            Value operator-() const;

            Value operator*(const Value& rhs) const;

            Value operator/(const Value& rhs) const;

            Value tanh() const;

            Value GeLU() const;

            Value Exp() const;

            Value ln() const;

            void operator()(double _val) const;

            void keepGrad(const bool& _clear) const;

            double getGradient() const;

            double getData() const;



    };
}

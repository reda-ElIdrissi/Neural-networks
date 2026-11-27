

namespace MICROGRAD {

    //usage de reference + vector dans graphManager va causer des problemes
    class AddBackwardPropStrategy {
        private:
            float& output_grad;
        public:
            AddBackwardPropStrategy(float& _output_grad) : output_grad(_output_grad) {}
            float operator()() {
                return output_grad;
            }

    };

    class MultBackwardPropStrategy{
        private:
            float& output_grad;
            float& other_value;
        public:
            MultBackwardPropStrategy(float& _output_grad, float& _other) : output_grad(_output_grad), other_value(_other) {}
            float operator()(){
                return other_value*output_grad;
            }
    }
}

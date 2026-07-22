using System;

namespace NeuralNet
{
    public class Neuron
    {
        public float[] Weights;
        public float Bias;

        public float[] LastInputs;
        public float LastInputSum;
        public float LastOutput;

        public float Gradient;

        private static Random random = new Random();

        public Neuron(int inputCount)
        {
            Weights = new float[inputCount];

            for (int i = 0; i < inputCount; i++)
            {
                Weights[i] = (float)(random.NextDouble() * 2.0 - 1.0);
            }

            Bias = (float)(random.NextDouble() * 2.0 - 1.0);
        }

        public float Compute(float[] inputs)
        {
            LastInputs = inputs;

            float sum = Bias;

            for (int i = 0; i < inputs.Length; i++)
            {
                sum += inputs[i] * Weights[i];
            }

            LastInputSum = sum;
            LastOutput = Sigmoid(sum);

            return LastOutput;
        }

        private float Sigmoid(float x)
        {
            return 1.0f / (1.0f + (float)Math.Exp(-x));
        }

        public float SigmoidDerivative()
        {
            return LastOutput * (1.0f - LastOutput);
        }
    }
}
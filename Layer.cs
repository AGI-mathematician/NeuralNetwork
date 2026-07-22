using System;

namespace NeuralNet
{
    public class Layer
    {
        public Neuron[] Neurons;

        public Layer(int inputCount, int neuronCount)
        {
            Neurons = new Neuron[neuronCount];

            for (int i = 0; i < neuronCount; i++)
            {
                Neurons[i] = new Neuron(inputCount);
            }
        }

        public float[] Compute(float[] inputs)
        {
            float[] outputs = new float[Neurons.Length];

            for (int i = 0; i < Neurons.Length; i++)
            {
                outputs[i] = Neurons[i].Compute(inputs);
            }

            return outputs;
        }
    }
}
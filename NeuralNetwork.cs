using System;

namespace NeuralNet
{
    public class NeuralNetwork
    {
        public Layer[] Layers;

        public NeuralNetwork(int inputCount, int[] hiddenLayers, int outputCount)
        {
            Layers = new Layer[hiddenLayers.Length + 1];

            // First hidden layer
            Layers[0] = new Layer(inputCount, hiddenLayers[0]);

            // Remaining hidden layers
            for (int i = 1; i < hiddenLayers.Length; i++)
            {
                Layers[i] = new Layer(hiddenLayers[i - 1], hiddenLayers[i]);
            }

            // Output layer
            Layers[Layers.Length - 1] =
                new Layer(hiddenLayers[hiddenLayers.Length - 1], outputCount);
        }

        public float[] Compute(float[] inputs)
        {
            float[] outputs = inputs;

            for (int i = 0; i < Layers.Length; i++)
            {
                outputs = Layers[i].Compute(outputs);
            }

            return outputs;
        }

        private float Loss(float prediction, float expected)
        {
            float error = expected - prediction;
            return error * error;
        }

        public float Train(
            float[] inputs,
            float[] expectedOutputs,
            float learningRate)
        {
            // Forward propagate through the network.
            float[] outputs = Compute(inputs);

            float totalLoss = 0.0f;

            for (int i = 0; i < outputs.Length; i++)
            {
                totalLoss += Loss(outputs[i], expectedOutputs[i]);
            }

            Layer outputLayer = Layers[Layers.Length - 1];

            //----------------------------------------------------
            // Calculate output gradients.
            //----------------------------------------------------

            for (int neuron = 0;
                 neuron < outputLayer.Neurons.Length;
                 neuron++)
            {
                Neuron current = outputLayer.Neurons[neuron];

                float prediction = current.LastOutput;
                float expected = expectedOutputs[neuron];

                float error = expected - prediction;

                current.Gradient =
                    error *
                    current.SigmoidDerivative();
            }

            //----------------------------------------------------
            // Hidden layer gradients start below...
            //----------------------------------------------------
            // Work backwards through every hidden layer.
            for (int layerIndex = Layers.Length - 2;
                 layerIndex >= 0;
                 layerIndex--)
            {
                Layer currentLayer = Layers[layerIndex];
                Layer nextLayer = Layers[layerIndex + 1];

                for (int neuronIndex = 0;
                     neuronIndex < currentLayer.Neurons.Length;
                     neuronIndex++)
                {
                    Neuron currentNeuron =
                        currentLayer.Neurons[neuronIndex];

                    float gradientSum = 0.0f;

                    // Every neuron in the next layer depends on
                    // this neuron's output.
                    for (int nextNeuronIndex = 0;
                         nextNeuronIndex < nextLayer.Neurons.Length;
                         nextNeuronIndex++)
                    {
                        Neuron nextNeuron =
                            nextLayer.Neurons[nextNeuronIndex];

                        gradientSum +=
                            nextNeuron.Weights[neuronIndex] *
                            nextNeuron.Gradient;
                    }

                    currentNeuron.Gradient =
                        gradientSum *
                        currentNeuron.SigmoidDerivative();
                }
            }

            //----------------------------------------------------
            // Update every weight and bias.
            //----------------------------------------------------

            for (int layerIndex = 0;
                 layerIndex < Layers.Length;
                 layerIndex++)
            {
                Layer currentLayer = Layers[layerIndex];

                for (int neuronIndex = 0;
                     neuronIndex < currentLayer.Neurons.Length;
                     neuronIndex++)
                {
                    Neuron neuron =
                        currentLayer.Neurons[neuronIndex];

                    for (int weightIndex = 0;
                         weightIndex < neuron.Weights.Length;
                         weightIndex++)
                    {
                        neuron.Weights[weightIndex] +=
                            learningRate *
                            neuron.Gradient *
                            neuron.LastInputs[weightIndex];
                    }

                    neuron.Bias +=
                        learningRate *
                        neuron.Gradient;
                }
            }
            return totalLoss;
        }
    }
}
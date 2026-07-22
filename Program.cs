using System;
using NeuralNet;

class Program
{
    static void Main()
    {
        NeuralNetwork network = new NeuralNetwork(
            inputCount: 2,
            hiddenLayers: new int[] { 2 },
            outputCount: 1);

        float[][] trainingInputs =
        {
            new float[] { 0, 0 },
            new float[] { 0, 1 },
            new float[] { 1, 0 },
            new float[] { 1, 1 }
        };

        float[][] expectedOutputs =
        {
            new float[] { 0 },
            new float[] { 1 },
            new float[] { 1 },
            new float[] { 0 }
        };

        float learningRate = 0.5f;

        for (int epoch = 0; epoch < 10000; epoch++)
        {
            float epochLoss = 0.0f;

            for (int i = 0; i < trainingInputs.Length; i++)
            {
                epochLoss += network.Train(
                    trainingInputs[i],
                    expectedOutputs[i],
                    learningRate);
            }

            if (epoch % 500 == 0)
            {
                Console.WriteLine($"Epoch {epoch}: Loss = {epochLoss:F4}");
            }
        }

        Console.WriteLine("Results:");

        for (int i = 0; i < trainingInputs.Length; i++)
        {
            float prediction =
                network.Compute(trainingInputs[i])[0];

            Console.WriteLine(
                $"{trainingInputs[i][0]} XOR {trainingInputs[i][1]} = {prediction:F4}");
        }
    }
}
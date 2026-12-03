package com.ehipte.neuralnetwork.mnist.weights;

public interface WeightInitializer {

    public double[] generateWeights(int inputs, int outputs);
}

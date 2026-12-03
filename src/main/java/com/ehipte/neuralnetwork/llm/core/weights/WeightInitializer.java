package com.ehipte.neuralnetwork.llm.core.weights;

public interface WeightInitializer {

    public double[] generateWeights(int inputs, int outputs);
}

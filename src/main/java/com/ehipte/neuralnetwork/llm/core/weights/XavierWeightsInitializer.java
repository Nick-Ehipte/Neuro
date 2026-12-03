package com.ehipte.neuralnetwork.llm.core.weights;

import java.util.Random;

public class XavierWeightsInitializer implements WeightInitializer {

    private final Random random = new Random();

    @Override
    public double[] generateWeights(int inputs, int outputs) {
        double[] weights = new double[inputs];
        double deviation = Math.sqrt(2.0 / (inputs + outputs));
        for (int i = 0; i < weights.length; i++) {
            weights[i] = random.nextGaussian(0, deviation);
        }
        return weights;
    }
}

package com.ehipte.neuralnetwork.mnist.loss;

public class CrossEntropyLossFunctionForLLM {

    private static final double EPSILON = 1e-15;

    public double calculateLoss(double predicted) {
        return -Math.log(Math.max(predicted, EPSILON));
    }

    public double[] calculateErrors(double[] predicted, int targetTokenId) {
        double[] errors = new double[predicted.length];
        System.arraycopy(predicted, 0, errors, 0, predicted.length);
        errors[targetTokenId] -= 1.0;
        return errors;
    }
}

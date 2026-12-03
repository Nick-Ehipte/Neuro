package com.ehipte.neuralnetwork.mnist.activation;

public class ReLUActivationFunction implements ActivationFunction {

    @Override
    public double activate(double input) {
        return Math.max(0, input);
    }

    @Override
    public double derivative(double input) {
        return input > 0 ? 1 : 0;
    }
}

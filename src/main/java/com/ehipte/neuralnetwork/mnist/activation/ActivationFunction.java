package com.ehipte.neuralnetwork.mnist.activation;

public interface ActivationFunction {

    double activate(double input);

    double derivative(double output);
}

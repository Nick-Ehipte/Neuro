package com.ehipte.neuralnetwork.llm.core.activation;

public interface ActivationFunction {

    double activate(double input);

    double derivative(double output);
}

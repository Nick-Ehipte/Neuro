package com.ehipte.neuralnetwork.llm.core.activation;

// to do убрать магические числа в константы
public class GeluActivationFunction implements ActivationFunction {

    @Override
    public double activate(double input) {
        return 0.5 * input * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (input + 0.044715 * Math.pow(input, 3))));
    }
    //to do Math.sqrt(2 / Math.PI) можно вынести в константу
    @Override
    public double derivative(double output) {
        double u = Math.sqrt(2 / Math.PI) * (output + 0.044715 * Math.pow(output, 3));
        return 0.5 * (1 + Math.tanh(u)) + (0.5 * output) * (1 - Math.pow(Math.tanh(u), 2)) * (Math.sqrt(2 / Math.PI) * (1 + 0.131415 * Math.pow(output, 2)));
    }
}

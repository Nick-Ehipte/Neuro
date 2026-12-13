package com.ehipte.neuralnetwork.llm.core.ffn;

import com.ehipte.neuralnetwork.llm.core.Trainable;
import com.ehipte.neuralnetwork.llm.core.activation.ActivationFunction;
import com.ehipte.neuralnetwork.llm.core.activation.GeluActivationFunction;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;

import java.util.ArrayList;
import java.util.List;


public class FeedForwardNetwork implements Trainable {

    private final List<LinearLayer> layers;
    private final ActivationFunction activationFunction;

    private FeedForwardNetwork(Builder builder) {
        this.layers = builder.layers;
        this.activationFunction = new GeluActivationFunction();
    }

    public static Builder builder() {
        return new Builder();
    }

    public double[][] forward(double[][] inputSignals) {
        double[][] signals = inputSignals.clone();
        for (int i = 0; i < layers.size(); i++) {
            if (i == layers.size() - 1) {
                signals = layers.get(i).forward(signals);
            } else {
                signals = layers.get(i).forward(signals);
                signals = applyActivationFunction(signals);
            }
        }
        return signals;
    }

    public double[][] backward(double[][] errors) {
        double[][] backpropagationErrors = errors.clone();
        for (int i = layers.size() - 1; i >= 0; i--) {
            if (i == 0) {
                backpropagationErrors = layers.get(i).backward(backpropagationErrors);
            } else {
                backpropagationErrors = layers.get(i).backward(backpropagationErrors);
                backpropagationErrors = applyDerivativeActivationFunction(backpropagationErrors, layers.get(i).getInput());
            }
        }
        return backpropagationErrors;
    }

    private double[][] applyActivationFunction(double[][] matrix) {
        double[][] matrixAfterActivation = new double[matrix.length][matrix[0].length];
        for (int i = 0; i < matrix.length; i++) {
            for (int j = 0; j < matrix[i].length; j++) {
                matrixAfterActivation[i][j] = activationFunction.activate(matrix[i][j]);
            }
        }
        return matrixAfterActivation;
    }


    private double[][] applyDerivativeActivationFunction(double[][] outputSignals, double[][] inputSignals) {
        double[][] output = new double[outputSignals.length][outputSignals[0].length];
        for (int i = 0; i < outputSignals.length; i++) {
            for (int j = 0; j < outputSignals[i].length; j++) {
                output[i][j] = outputSignals[i][j] * activationFunction.derivative(inputSignals[i][j]);
            }
        }
        return output;
    }

    @Override
    public List<Parameter<?>> getParameters() {
        List<Parameter<?>> parameters = new ArrayList<>();
        for (LinearLayer layer : layers) {
            parameters.addAll(layer.getParameters());
        }
        return parameters;
    }

    @Override
    public void clearGradients() {
        for (LinearLayer layer : layers) {
            layer.clearGradients();
        }
    }

    public static class Builder {

        private final List<LinearLayer> layers = new ArrayList<>();

        public Builder linearLayer(int inputVectorSize, int outputVectorSize) {

            if (inputVectorSize <= 0) {
                throw new IllegalArgumentException("Размер входного вектора не может быть меньше 0");
            }

            if (outputVectorSize <= 0) {
                throw new IllegalArgumentException("Размер выходного вектора не может быть меньше 0");
            }

            LinearLayer layer = new LinearLayer(inputVectorSize, outputVectorSize);
            this.layers.add(layer);
            return this;
        }

        public FeedForwardNetwork build() {

            if (layers.isEmpty() || layers.size() == 1) {
                throw new IllegalArgumentException("Слоёв в нейросети должно быть больше 1");
            }
            for (int i = 0; i < layers.size(); i++) {
                if (i == 0) {
                    continue;
                }
                if (layers.get(i).getInputVectorSize() != layers.get(i - 1).getOutputVectorSize()) {
                    throw new IllegalArgumentException("Несовпадение размерности входящих и выходящих векторов между слоями.");
                }
            }

            return new FeedForwardNetwork(this);
        }
    }
}

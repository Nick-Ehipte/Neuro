package com.ehipte.neuralnetwork.mnist.core;

public class NetworkLayer {

    private final Neuron[] neurons;

    private boolean isFirstLayer = false;
    private boolean isLastLayer = false;

    public NetworkLayer(int neuronsCount, int inputSize) {
        this.neurons = new Neuron[neuronsCount];
        for (int i = 0; i < neuronsCount; i++) {
            neurons[i] = new Neuron(inputSize, neuronsCount);
        }
    }

    public double[] propagationSignal(double[] inputSignals) {
        if (isFirstLayer) {
            return inputSignals;
        }

        double[] output = new double[neurons.length];

        for (int i = 0; i < neurons.length; i++) {
            output[i] = neurons[i].calculateOutputSignal(inputSignals);
        }
        return output;
    }

    public double[] backpropagationError(double[] errors, NetworkLayer nextLayer) {
        if (isLastLayer) {
            for (int i = 0; i < neurons.length; i++) {
                neurons[i].setError(errors[i]);
            }
            return errors;
        } else {
            if (!(errors.length == nextLayer.neurons.length)) {
                throw new IllegalStateException("Несовпадение количества ошибок и количества нейронов");
            }
            if (!(nextLayer.neurons[0].getWeight().length == neurons.length)) {
                throw new IllegalStateException("Несовпадение количества весов следующего слоя и количества нейронов предыдущего");
            }
            double[] errorsOutput = new double[neurons.length];
            for (int i = 0; i < neurons.length; i++) {
                double error = 0.0;
                for (int j = 0; j < errors.length; j++) {
                    error += errors[j] * nextLayer.getNeurons()[j].getWeight()[i];
                }
                errorsOutput[i] = error;
                neurons[i].setError(error);
            }
            return errorsOutput;
        }
    }

    public double[] calculateOutputLinearInputError(double[] errors) {
        if (errors.length != neurons.length) {
            throw new IllegalStateException("Несовпадение количества ошибок и нейронов");
        }
        double[] errorsOutput = new double[neurons[0].getWeight().length];
        for (int i = 0; i < errorsOutput.length; i++) {
            double error = 0.0;
            for (int j = 0; j < errors.length; j++) {
                error += errors[j] * neurons[j].getWeight()[i];
            }
            errorsOutput[i] = error;
            neurons[i].setError(error);
        }
        return errorsOutput;
    }

    public void updateWeights(double learningRate) {
        for (Neuron neuron : neurons) {
            neuron.updateWeights(learningRate);
        }
    }

    public void updateBiases(double learningRate) {
        for (Neuron neuron : neurons) {
            neuron.updateBias(learningRate);
        }
    }

    public boolean isFirstLayer() {
        return isFirstLayer;
    }

    public void setFirstLayer(boolean firstLayer) {
        if (isLastLayer) {
            throw new IllegalStateException("Слой уже помечен как выходной");
        }
        isFirstLayer = firstLayer;
    }

    public boolean isLastLayer() {
        return isLastLayer;
    }

    public void setLastLayer(boolean lastLayer) {
        if (isFirstLayer) {
            throw new IllegalStateException("Слой уже помечен как входной");
        }
        isLastLayer = lastLayer;
    }

    public Neuron[] getNeurons() {
        return neurons;
    }
}

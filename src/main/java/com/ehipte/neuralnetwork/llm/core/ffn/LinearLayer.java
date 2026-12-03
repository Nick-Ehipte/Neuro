package com.ehipte.neuralnetwork.llm.core.ffn;

import com.ehipte.neuralnetwork.llm.core.Trainable;
import com.ehipte.neuralnetwork.llm.core.activation.ActivationFunction;
import com.ehipte.neuralnetwork.llm.core.activation.GeluActivationFunction;
import com.ehipte.neuralnetwork.llm.core.parameters.MatrixParameter;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;
import com.ehipte.neuralnetwork.llm.core.parameters.VectorParameter;
import com.ehipte.neuralnetwork.llm.core.weights.WeightInitializer;
import com.ehipte.neuralnetwork.llm.core.weights.XavierWeightsInitializer;
import com.ehipte.neuralnetwork.llm.utils.Matrix;

import java.util.Arrays;
import java.util.List;

public class LinearLayer implements Trainable {

    private final Parameter<double[][]> weights;
    private final Parameter<double[]> bias;
    private final ActivationFunction activationFunction;
    private final WeightInitializer weightInitializer;

    private double[][] input;
    private final int outputVectorSize;
    private final int inputVectorSize;

    public LinearLayer(int inputVectorSize, int outputVectorSize) {
        this.inputVectorSize = inputVectorSize;
        this.outputVectorSize = outputVectorSize;
        this.weights = new MatrixParameter(new double[inputVectorSize][outputVectorSize], new double[inputVectorSize][outputVectorSize]);
        this.bias = new VectorParameter(new double[outputVectorSize], new double[outputVectorSize]);
        this.activationFunction = new GeluActivationFunction();
        this.weightInitializer = new XavierWeightsInitializer();
        initializeParameters(inputVectorSize, outputVectorSize);
    }

    public double[][] forward(double[][] inputSignals) {
        input = inputSignals;
        double[][] output = Matrix.multiply(inputSignals, weights.getValues());
        for (int i = 0; i < output.length; i++) {
            for (int j = 0; j < output[i].length; j++) {
                output[i][j] = output[i][j] + bias.getValues()[j];
            }
        }
        for (int i = 0; i < output.length; i++) {
            for (int j = 0; j < output[i].length; j++) {
                output[i][j] = activationFunction.activate(output[i][j]);
            }
        }
        return output;
    }

    /**
     * Обратное распространение ошибки
     *
     * @param errors матрица входящих на слой ошибок
     * @return матрица выходящих из слоя ошибок.
     */
    public double[][] backward(double[][] errors) {
        double[][] weightGradients = Matrix.multiply(Matrix.transpose(input), errors);
        double[] biasGradients = calculateBiasGradients(errors);
        updateWeightsGradients(weights, weightGradients);
        updateBiasGradients(bias, biasGradients);
        double[][] backpropagationErrors = Matrix.multiply(errors, Matrix.transpose(weights.getValues()));
        return backpropagationErrors;
    }

    /**
     * Вычисляет градиенты для bias. Матрица, потому что Parameter использует матрицу для универсальности.
     *
     * @param errors входящая матрица ошибок
     * @return матрица градиентов
     */
    private double[] calculateBiasGradients(double[][] errors) {
        double[] biasGradients = new double[outputVectorSize];
        for (int i = 0; i < outputVectorSize; i++) {
            for (int j = 0; j < errors.length; j++) {
                biasGradients[i] += errors[j][i];
            }
        }
        return biasGradients;
    }

    /**
     * Обновление градиентов у весов. Цикл используется потому что матрица градиентов неизменяемое поле.
     *
     * @param parameter параметр
     * @param gradients матрица градиентов.
     */
    public void updateWeightsGradients(Parameter<double[][]> parameter, double[][] gradients) {
        for (int i = 0; i < parameter.getGradients().length; i++) {
            parameter.getGradients()[i] = gradients[i];
        }
    }

    /**
     * Обновление градиентов у bias. Цикл используется потому что массив градиентов неизменяемое поле.
     *
     * @param parameter параметр
     * @param gradients массив градиентов.
     */
    public void updateBiasGradients(Parameter<double[]> parameter, double[] gradients) {
        for (int i = 0; i < parameter.getGradients().length; i++) {
            parameter.getGradients()[i] = gradients[i];
        }
    }

    /**
     * Инициализирует матрицы весов
     *
     * @param inputs  количество входных параметров (размер входного вектора)
     * @param outputs количество выходных параметров (размер выходного вектора)
     */
    private void initializeParameters(int inputs, int outputs) {
        for (int i = 0; i < weights.getValues().length; i++) {
            weights.getValues()[i] = weightInitializer.generateWeights(outputs, inputs);
        }
        Arrays.fill(bias.getGradients(), 0);
    }

    @Override
    public List<Parameter<?>> getParameters() {
        return List.of(weights, bias);
    }

    public int getOutputVectorSize() {
        return outputVectorSize;
    }

    public int getInputVectorSize() {
        return inputVectorSize;
    }
}

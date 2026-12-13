package com.ehipte.neuralnetwork.llm.core.transformer;

import com.ehipte.neuralnetwork.llm.core.Trainable;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;
import com.ehipte.neuralnetwork.llm.core.parameters.VectorParameter;

import java.util.Arrays;
import java.util.List;

/**
 * Класс выполняющий нормализацию входных векторов.
 */
public class LayerNormalizer implements Trainable {

    private double[][] normalizedVectors;
    private double[] dispersions;

    /**
     * Малое значение используемое для избегания ситуации деления на 0.
     */
    private static final double EPSILON = 1e-5;

    /**
     * Обучаемые коэффициенты масштабирования. Изначально все коэффициенты равны 1.
     */
    private final Parameter<double[]> scale;

    /**
     * Обучаемые коэффициенты смещения. Изначально все коэффициенты равны 0.
     */
    private final Parameter<double[]> shift;

    public LayerNormalizer(int modelDimension, int inputVectorsCount) {
        this.scale = new VectorParameter(new double[modelDimension], new double[modelDimension]);
        this.shift = new VectorParameter(new double[modelDimension], new double[modelDimension]);
        this.dispersions = new double[inputVectorsCount];
        this.normalizedVectors = new double[inputVectorsCount][modelDimension];
        initializeParameters();
    }

    /**
     * Нормализуем входную последовательность векторов.
     *
     * @param inputVectors входная последовательность векторов
     * @return нормализованная матрица векторов
     */
    public double[][] forward(double[][] inputVectors) {
        double[][] output = new double[inputVectors.length][inputVectors[0].length];
        for (int i = 0; i < inputVectors.length; i++) {
            double mean = calculateMean(inputVectors[i]);
            dispersions[i] = calculateDispersion(inputVectors[i], mean);
            normalizedVectors[i] = normalizeVector(inputVectors[i], mean, dispersions[i]);
        }
        for (int i = 0; i < inputVectors.length; i++) {
            for (int j = 0; j < inputVectors[i].length; j++) {
                output[i][j] = normalizedVectors[i][j] * scale.getValues()[j] + shift.getValues()[j];
            }
        }
        return output;
    }

    /**
     * Проводим нормализацию вектора, масштабирование и смещение его значений согласно коэффициентам.
     *
     * @param inputVector входной вектор
     * @param mean        среднее значение вектора
     * @param dispersion  дисперсия вектора
     * @return нормализованный вектор, значение которого масштабированы и смещены согласно коэффициентам.
     */
    private double[] normalizeVector(double[] inputVector, double mean, double dispersion) {
        double[] normalizedVector = new double[inputVector.length];
        for (int i = 0; i < inputVector.length; i++) {
            normalizedVector[i] = ((inputVector[i] - mean) / Math.sqrt(dispersion + EPSILON));
        }
        return normalizedVector;
    }

    /**
     * Обратное распространение ошибки
     *
     * @param errors входящая матрица ошибок
     * @return матрицу ошибок
     */
    public double[][] backward(double[][] errors) {
        double[][] backpropagationErrors = new double[errors.length][errors[0].length];
        double[][] nonAccumulatedScaleGradients = calculateScaleGradients(errors);
        double[] shiftGradients = accumulateGradients(errors);
        double[] scaleGradients = accumulateGradients(nonAccumulatedScaleGradients);

        updateGradients(shift, shiftGradients);
        updateGradients(scale, scaleGradients);

        double[][] scaledErrors = calculateScaledErrors(errors);
        for (int i = 0; i < errors.length; i++) {
            double meanScaledError = calculateMean(scaledErrors[i]);
            double meanQ = calculateMeanQ(normalizedVectors[i], scaledErrors[i]);
            for (int j = 0; j < errors[i].length; j++) {
                backpropagationErrors[i][j] = (1 / Math.sqrt(dispersions[i] + EPSILON)) *
                        (scaledErrors[i][j] - meanScaledError - (normalizedVectors[i][j] * meanQ));
            }
        }
        return backpropagationErrors;
    }

    /**
     * Рассчитывает взвешенную входящую ошибку
     *
     * @param errors входящие ошибки
     * @return матрица взвешенных входящих ошибок
     */
    private double[][] calculateScaledErrors(double[][] errors) {
        double[][] scaledErrors = new double[errors.length][errors[0].length];
        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < errors[i].length; j++) {
                scaledErrors[i][j] = errors[i][j] * scale.getValues()[j];
            }
        }
        return scaledErrors;
    }

    /**
     * Рассчитывает среднее взвешенной ошибки, умноженной на нормализованный вход.
     *
     * @param normalizedVector     нормализованный вектор отправляемый при прямом проходе
     * @param scaledErrorForVector взвешенные входящие ошибки для данного вектора
     * @return среднее взвешенной ошибки, умноженной на нормализованный вход.
     */
    private double calculateMeanQ(double[] normalizedVector, double[] scaledErrorForVector) {
        double meanQ = 0.0;
        for (int i = 0; i < normalizedVector.length; i++) {
            meanQ += scaledErrorForVector[i] * normalizedVector[i];
        }
        return meanQ / normalizedVector.length;
    }

    /**
     * Рассчитывает не аккумулированные ошибки для специальных параметров scale
     *
     * @param errors ошибки распространяемые от следующего слоя
     */
    private double[][] calculateScaleGradients(double[][] errors) {
        double[][] nonAccumulatedScaleGradients = new double[errors.length][errors[0].length];
        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < errors[i].length; j++) {
                nonAccumulatedScaleGradients[i][j] = errors[i][j] * normalizedVectors[i][j];
            }
        }
        return nonAccumulatedScaleGradients;
    }

    /**
     * Обновление градиентов у параметров. Цикл используется потому что массив градиентов неизменяемое поле.
     *
     * @param parameter параметр
     * @param gradients массив градиентов.
     */
    public void updateGradients(Parameter<double[]> parameter, double[] gradients) {
        for (int i = 0; i < parameter.getGradients().length; i++) {
            parameter.getGradients()[i] += gradients[i];
        }
    }

    /**
     * Накапливает градиент из матрицы
     *
     * @param nonAccumulatedGradients не аккумулированные градиенты
     * @return вектор аккумулированных градиентов
     */
    private double[] accumulateGradients(double[][] nonAccumulatedGradients) {
        double[] accumulatedGradients = new double[nonAccumulatedGradients[0].length];
        for (int i = 0; i < nonAccumulatedGradients[0].length; i++) {
            for (int j = 0; j < nonAccumulatedGradients.length; j++) {
                accumulatedGradients[i] += nonAccumulatedGradients[j][i];
            }
        }
        return accumulatedGradients;
    }

    /**
     * Рассчитываем среднее значение вектора.
     *
     * @param inputVector входной вектор
     * @return среднее значение вектора
     */
    private double calculateMean(double[] inputVector) {
        double sum = 0.0;
        for (double v : inputVector) {
            sum += v;
        }
        return sum / inputVector.length;
    }

    /**
     * Рассчитываем дисперсию вектора.
     *
     * @param inputVector входной вектор
     * @param mean        среднее значение вектора
     * @return дисперсию вектора
     */
    private double calculateDispersion(double[] inputVector, double mean) {
        double sum = 0.0;
        for (double v : inputVector) {
            sum += Math.pow(v - mean, 2);
        }
        return sum / inputVector.length;
    }

    /**
     * Инициализируем обучающие коэффициенты масштабирования и смещения. Коэффициенты масштабирования заполняем единицами,
     * а смещения нулями.
     */
    private void initializeParameters() {
        Arrays.fill(scale.getValues(), 1);
        Arrays.fill(shift.getValues(), 0);
    }

    @Override
    public List<Parameter<?>> getParameters() {
        return List.of(scale, shift);
    }

    @Override
    public void clearGradients() {
        Arrays.fill(scale.getGradients(), 0);
        Arrays.fill(shift.getGradients(), 0);
    }
}

package com.ehipte.neuralnetwork.transformer;

import java.util.Arrays;

/**
 * Класс выполняющий нормализацию входных векторов.
 */
public class LayerNormalizer {

    private double[][] normalizedVectors;
    private double[][] errors;
    private double[][] shiftErrors;
    private double[][] scaleErrors;
    private double[] dispersions;

    /**
     * Малое значение используемое для избегания ситуации деления на 0.
     */
    private static final double EPSILON = 1e-5;

    /**
     * Обучаемые коэффициенты масштабирования. Изначально все коэффициенты равны 1.
     */
    private final double[] scale;

    /**
     * Обучаемые коэффициенты смещения. Изначально все коэффициенты равны 0.
     */
    private final double[] shift;

    public LayerNormalizer(int modelDimension, int inputVectorsCount) {
        this.errors = new double[inputVectorsCount][modelDimension];
        this.scaleErrors = new double[inputVectorsCount][modelDimension];
        this.shiftErrors = new double[inputVectorsCount][modelDimension];
        this.scale = new double[modelDimension];
        this.shift = new double[modelDimension];
        this.dispersions = new double[inputVectorsCount];
        initialize(modelDimension);
    }

    /**
     * Нормализуем входную последовательность векторов.
     *
     * @param inputVectors входная последовательность векторов
     * @return нормализованная матрица векторов
     */
    public double[][] normalize(double[][] inputVectors) {
        double[][] normalizedVectors = new double[inputVectors.length][];
        for (int i = 0; i < inputVectors.length; i++) {
            double mean = calculateMean(inputVectors[i]);
            dispersions[i] = calculateDispersion(inputVectors[i], mean);
            normalizedVectors[i] = normalizeVector(inputVectors[i], mean, dispersions[i]);
        }
        this.normalizedVectors = normalizedVectors;
        return normalizedVectors;
    }

    /**
     * Обратное распространение ошибки
     *
     * @param errors входящая матрица ошибок
     * @return матрицу ошибок
     */
    public double[][] backpropagation(double[][] errors) {
        double[][] backpropagationErrors = new double[errors.length][errors[0].length];
        calculateShiftAndScaleErrors(errors);

        double[][] scaledErrors = calculateScaledErrors(errors);
        for (int i = 0; i < errors.length; i++) {
            double meanScaledError = calculateMean(scaledErrors[i]);
            double meanQ = calculateMeanQ(normalizedVectors[i], scaledErrors[i]);
            for (int j = 0; j < errors[i].length; j++) {
                backpropagationErrors[i][j] = (1 / Math.sqrt(dispersions[i] + EPSILON)) *
                        (scaledErrors[i][j] - meanScaledError - (normalizedVectors[i][j] * meanQ));
            }
        }
        errors = backpropagationErrors;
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
                scaledErrors[i][j] = errors[i][j] * scale[j];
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
     * Рассчитывает не аккумулированные ошибки для специальных параметров scale и shift
     *
     * @param errors ошибки распространяемые от следующего слоя
     */
    private void calculateShiftAndScaleErrors(double[][] errors) {
        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < errors[i].length; j++) {
                shiftErrors[i][j] = errors[i][j];
                scaleErrors[i][j] = errors[i][j] * normalizedVectors[i][j];
            }
        }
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
     * Проводим нормализацию вектора, масштабирование и смещение его значений согласно коэффициентам.
     *
     * @param inputVector входной вектор
     * @param mean        среднее значение вектора
     * @param dispersion  дисперсия вектора
     * @return нормализованный вектор, значение которого масштабированы и смещены согласно коэффициентам.
     */
    private double[] normalizeVector(double[] inputVector, double mean, double dispersion) {
        for (int i = 0; i < inputVector.length; i++) {
            inputVector[i] = ((inputVector[i] - mean) / Math.sqrt(dispersion + EPSILON)) * scale[i] + shift[i];
        }
        return inputVector;
    }

    /**
     * Инициализируем обучающие коэффициенты масштабирования и смещения. Коэффициенты масштабирования заполняем единицами,
     * а смещения нулями.
     *
     * @param modelDimension размер вектора
     */
    private void initialize(int modelDimension) {
        Arrays.fill(scale, 1);
        Arrays.fill(shift, 0);
    }
}

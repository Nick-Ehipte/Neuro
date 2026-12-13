package com.ehipte.neuralnetwork.llm.core.transformer.attention;

import com.ehipte.neuralnetwork.llm.core.Trainable;
import com.ehipte.neuralnetwork.llm.core.activation.SoftmaxActivationFunction;
import com.ehipte.neuralnetwork.llm.core.parameters.MatrixParameter;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;
import com.ehipte.neuralnetwork.llm.core.transformer.Dropout;
import com.ehipte.neuralnetwork.llm.core.weights.WeightInitializer;
import com.ehipte.neuralnetwork.llm.core.weights.XavierWeightsInitializer;
import com.ehipte.neuralnetwork.llm.utils.Matrix;

import java.util.Arrays;
import java.util.List;

/**
 * Класс реализующий механизм самовнимания
 */
public class SelfAttention implements Trainable {

    private final SoftmaxActivationFunction softmaxFunction;
    private final WeightInitializer weightInitializer;
    private final Dropout dropout;
    private double[][] input;
    private double[][] dropoutMask;

    private double[][] keyVectors;
    private double[][] queryVectors;
    private double[][] valueVectors;
    private double[][] attentionWeights;
    private double[][] attentionWeightsAfterDropout;

    /**
     * Веса векторов ключей
     */
    private final Parameter<double[][]> keyWeights;

    /**
     * Веса векторов запросов
     */

    private final Parameter<double[][]> queryWeights;

    /**
     * Веса векторов значений
     */
    private final Parameter<double[][]> valueWeights;

    /**
     * Выходной размер контекстного вектора
     */
    private final int outputVectorSize;

    public SelfAttention(int modelDimension, int outputVectorSize, double dropoutRate) {
        this.softmaxFunction = new SoftmaxActivationFunction();
        this.weightInitializer = new XavierWeightsInitializer();
        this.dropout = new Dropout(dropoutRate);
        this.outputVectorSize = outputVectorSize;
        this.keyWeights = new MatrixParameter(new double[modelDimension][outputVectorSize], new double[modelDimension][outputVectorSize]);
        this.queryWeights = new MatrixParameter(new double[modelDimension][outputVectorSize], new double[modelDimension][outputVectorSize]);
        this.valueWeights = new MatrixParameter(new double[modelDimension][outputVectorSize], new double[modelDimension][outputVectorSize]);
        initializeParameters(modelDimension, outputVectorSize);
    }

    /**
     * Прямое распространение сигнала. Генерирует контекстные вектора для каждого из входящих векторов.
     *
     * @param inputTokenEmbedding последовательность векторов
     * @param isTraining          булевый флаг, обозначающий тренировочный это запрос или нет.
     * @return матрицу контекстных векторов
     */
    public double[][] forward(double[][] inputTokenEmbedding, boolean isTraining) {
        input = inputTokenEmbedding;
        double[][] contextVectors;

        keyVectors = Matrix.multiply(input, keyWeights.getValues());
        queryVectors = Matrix.multiply(input, queryWeights.getValues());
        valueVectors = Matrix.multiply(input, valueWeights.getValues());

        double[][] attentionScores = calculateAttentionScoreMatrix(queryVectors, keyVectors, outputVectorSize);
        double[][] hideMask = generateHideMask(inputTokenEmbedding.length);
        attentionWeights = applyHideMask(attentionScores, hideMask);
        attentionWeights = applySoftmax(attentionWeights);
        if (isTraining) {
            dropoutMask = dropout.generateDropoutMask(attentionWeights.length, attentionWeights[0].length);
            attentionWeightsAfterDropout = dropout.applyDropoutMaskAndScale(attentionWeights, dropoutMask);
            contextVectors = Matrix.multiply(attentionWeightsAfterDropout, valueVectors);
        } else {
            contextVectors = Matrix.multiply(attentionWeights, valueVectors);
        }
        return contextVectors;
    }

    /**
     * Обратное распространение сигнала.
     *
     * @param errors матрица входящих ошибок
     * @return матрица выходящих ошибок
     */
    public double[][] backward(double[][] errors) {
        double[][] attentionScoreErrors = new double[attentionWeights.length][attentionWeights[0].length];

        double[][] valueErrors = Matrix.multiply(Matrix.transpose(attentionWeightsAfterDropout), errors);
        double[][] attentionWeightsErrors = Matrix.multiply(errors, Matrix.transpose(valueVectors));
        attentionWeightsErrors = dropout.applyDropoutMaskAndScale(attentionWeightsErrors, dropoutMask);

        for (int i = 0; i < attentionWeights.length; i++) {
            double sum = 0.0;

            for (int j = 0; j < attentionWeights[i].length; j++) {
                sum += attentionWeightsErrors[i][j] * attentionWeights[i][j];
            }
            for (int j = 0; j < attentionWeights[i].length; j++) {
                attentionScoreErrors[i][j] = attentionWeights[i][j] * (attentionWeightsErrors[i][j] - sum);
            }
        }

        double[][] queryErrors = Matrix.multiply(attentionScoreErrors, keyVectors);
        for (int i = 0; i < queryErrors.length; i++) {
            for (int j = 0; j < queryVectors[i].length; j++) {
                queryErrors[i][j] /= Math.sqrt(outputVectorSize);
            }
        }

        double[][] keyErrors = Matrix.multiply(Matrix.transpose(attentionScoreErrors), queryVectors);
        for (int i = 0; i < keyVectors.length; i++) {
            for (int j = 0; j < keyVectors[i].length; j++) {
                keyErrors[i][j] /= Math.sqrt(outputVectorSize);
            }
        }

        double[][] valueWeightsGradients = Matrix.multiply(Matrix.transpose(input), valueErrors);
        double[][] keyWeightsGradients = Matrix.multiply(Matrix.transpose(input), keyErrors);
        double[][] queryWeightsGradients = Matrix.multiply(Matrix.transpose(input), queryErrors);

        double[][] backpropagationErrorsFromValue = Matrix.multiply(valueErrors, Matrix.transpose(valueWeights.getValues()));
        double[][] backpropagationErrorsFromKey = Matrix.multiply(keyErrors, Matrix.transpose(keyWeights.getValues()));
        double[][] backpropagationErrorsFromQuery = Matrix.multiply(queryErrors, Matrix.transpose(queryWeights.getValues()));

        double[][] backpropagationErrors = sumErrorsFromProjections(backpropagationErrorsFromValue, backpropagationErrorsFromQuery, backpropagationErrorsFromKey);
        updateGradients(queryWeights, queryWeightsGradients);
        updateGradients(keyWeights, keyWeightsGradients);
        updateGradients(valueWeights, valueWeightsGradients);

        return backpropagationErrors;
    }

    /**
     * Вычисляет выходную ошибку путём суммирования всех ошибок линейных проекций.
     *
     * @param backpropagationErrorsFromValue ошибка по общему входу, пришедшая через ветку value.
     * @param backpropagationErrorsFromQuery ошибка по общему входу, пришедшая через ветку query.
     * @param backpropagationErrorsFromKey   ошибка по общему входу, пришедшая через ветку key.
     * @return матрица ошибок
     */
    private double[][] sumErrorsFromProjections(double[][] backpropagationErrorsFromValue, double[][] backpropagationErrorsFromQuery, double[][] backpropagationErrorsFromKey) {
        double[][] backpropagationErrors = new double[input.length][input[0].length];
        for (int i = 0; i < backpropagationErrors.length; i++) {
            for (int j = 0; j < backpropagationErrors[i].length; j++) {
                backpropagationErrors[i][j] = backpropagationErrorsFromValue[i][j] + backpropagationErrorsFromQuery[i][j]
                        + backpropagationErrorsFromKey[i][j];
            }
        }
        return backpropagationErrors;
    }

    /**
     * Вычисляет матрицу показателей внимания. Масштабирует показатели внимания.
     * Каждый показатель внимания делится на квадратный корень размерности выходного вектора, для того чтобы значения не были слишком большими.
     *
     * @param queryVectors вектора для которого вычисляется показатель внимания
     * @param keysVectors  вектора относительно которого вычисляется показатель внимания
     * @return матрицу показателей внимания
     */
    private double[][] calculateAttentionScoreMatrix(double[][] queryVectors, double[][] keysVectors, int outputVectorSize) {
        double[][] attentionScoreMatrix = Matrix.multiply(queryVectors, Matrix.transpose(keysVectors));
        for (int i = 0; i < attentionScoreMatrix.length; i++) {
            for (int j = 0; j < attentionScoreMatrix[i].length; j++) {
                attentionScoreMatrix[i][j] /= Math.sqrt(outputVectorSize);
            }
        }
        return attentionScoreMatrix;
    }

    /**
     * Нормализует весовые коэффициенты применяя функцию softmax.
     *
     * @param attentionScores матрица показателей внимания
     * @return возвращает матрицу весов внимания
     */
    private double[][] applySoftmax(double[][] attentionScores) {
        double[][] normalizedAttentionWeights = new double[attentionScores.length][attentionScores[0].length];
        for (int i = 0; i < attentionScores.length; i++) {
            normalizedAttentionWeights[i] = softmaxFunction.activate(attentionScores[i]);
        }
        return normalizedAttentionWeights;
    }

    /**
     * Применяет маску сокрытия к матрице весов внимания. Отсеянные позиции принимают значение Double.NEGATIVE_INFINITY.
     *
     * @param attentionWeights матрица весов внимания
     * @param hideMask         маска сокрытия
     * @return возвращает матрицу весов внимания, где значения выше диагонали матрицы отсеяны.
     */
    private double[][] applyHideMask(double[][] attentionWeights, double[][] hideMask) {
        double[][] hided = new double[attentionWeights.length][attentionWeights[0].length];
        for (int i = 0; i < attentionWeights.length; i++) {
            for (int j = 0; j < attentionWeights[i].length; j++) {
                if (hideMask[i][j] == Double.NEGATIVE_INFINITY) {
                    hided[i][j] = Double.NEGATIVE_INFINITY;
                } else {
                    hided[i][j] = attentionWeights[i][j];
                }
            }
        }
        return hided;
    }

    /**
     * Генерирует маску сокрытия используемую для сокрытия следующих за вектором весов для каждого
     * вектора в последовательности.
     *
     * @param numberOfInputEmbeddings размер входной последовательности векторов
     * @return маску сокрытия, где позиции выше диагонали матрицы принимают значение NEGATIVE_INFINITY,
     * позиции ниже остаются без изменений.
     */
    private double[][] generateHideMask(int numberOfInputEmbeddings) {
        double[][] hideMask = new double[numberOfInputEmbeddings][numberOfInputEmbeddings];
        for (int i = 0; i < hideMask.length; i++) {
            for (int j = 0; j < hideMask[i].length; j++) {
                if (i >= j) {
                    hideMask[i][j] = 1;
                } else {
                    hideMask[i][j] = Double.NEGATIVE_INFINITY;
                }
            }
        }
        return hideMask;
    }

    /**
     * Обновление градиентов у параметров. Цикл используется потому что матрица градиентов неизменяемое поле.
     *
     * @param parameter параметр
     * @param gradients матрица градиентов.
     */
    public void updateGradients(Parameter<double[][]> parameter, double[][] gradients) {
        for (int i = 0; i < parameter.getGradients().length; i++) {
            for (int j = 0; j < parameter.getGradients()[i].length; j++) {
                parameter.getGradients()[i][j] += gradients[i][j];
            }
        }
    }

    /**
     * Инициализирует матрицы весов
     *
     * @param inputs  количество входных параметров (размер входного вектора)
     * @param outputs количество выходных параметров (размер выходного вектора)
     */
    private void initializeParameters(int inputs, int outputs) {
        //to do переделать инициализатор на работу с матрицами
        //костыль, поменял местами inputs и outputs, чтобы размерности были правильные
        for (int i = 0; i < keyWeights.getValues().length; i++) {
            keyWeights.getValues()[i] = weightInitializer.generateWeights(outputs, inputs);
        }
        for (int i = 0; i < queryWeights.getValues().length; i++) {
            queryWeights.getValues()[i] = weightInitializer.generateWeights(outputs, inputs);
        }
        for (int i = 0; i < valueWeights.getValues().length; i++) {
            valueWeights.getValues()[i] = weightInitializer.generateWeights(outputs, inputs);
        }
    }

    public int getOutputVectorSize() {
        return outputVectorSize;
    }

    @Override
    public List<Parameter<?>> getParameters() {
        return List.of(queryWeights, keyWeights, valueWeights);
    }

    @Override
    public void clearGradients() {
        for (double[] gradient : keyWeights.getGradients()) {
            Arrays.fill(gradient, 0);
        }
        for (double[] gradient : queryWeights.getGradients()) {
            Arrays.fill(gradient, 0);
        }
        for (double[] gradient : valueWeights.getGradients()) {
            Arrays.fill(gradient, 0);
        }
    }
}
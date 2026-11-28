package com.ehipte.neuralnetwork.attention;

import com.ehipte.neuralnetwork.activation.SoftmaxActivationFunction;
import com.ehipte.neuralnetwork.transformer.Dropout;
import com.ehipte.neuralnetwork.weights.WeightInitializer;
import com.ehipte.neuralnetwork.weights.XavierWeightsInitializer;

import java.util.Arrays;

/**
 * Класс реализующий механизм самовнимания
 */
public class SelfAttention {

    private final SoftmaxActivationFunction softmaxFunction;
    private final WeightInitializer weightInitializer;
    private final Dropout dropout;
    private double[][] input;
    private double[][] dropoutMask;

    private double[][] keyVectors;
    private double[][] queryVectors;
    private double[][] valueVectors;
    private double[][] attentionWeights;

    private double[][] keyWeightsErrors;
    private double[][] queryWeightsErrors;
    private double[][] valueWeightsErrors;

    /**
     * Веса векторов ключей
     */
    private double[][] keyWeights;

    /**
     * Веса векторов запросов
     */

    private double[][] queryWeights;

    /**
     * Веса векторов значений
     */
    private double[][] valueWeights;

    /**
     * Выходной размер контекстного вектора
     */
    private final int outputVectorSize;

    public SelfAttention(int inputEmbeddingSize, int inputVectorsCount, int outputVectorSize, double dropoutRate) {
        this.softmaxFunction = new SoftmaxActivationFunction();
        this.weightInitializer = new XavierWeightsInitializer();
        this.dropout = new Dropout(dropoutRate);
        this.outputVectorSize = outputVectorSize;
        //скорее всего ошибка в размерах
        this.valueWeightsErrors = new double[inputVectorsCount][outputVectorSize];
        this.keyWeightsErrors = new double[inputVectorsCount][outputVectorSize];
        this.queryWeightsErrors = new double[inputVectorsCount][outputVectorSize];


        initializeWeightsMatrix(inputEmbeddingSize, outputVectorSize);
    }

    /**
     * Генерирует контекстные вектора для каждого из входящих векторов.
     *
     * @param inputTokenEmbedding последовательность векторов
     * @return матрицу контекстных векторов
     */
    public double[][] generateContextVectors(double[][] inputTokenEmbedding) {
        input = inputTokenEmbedding;
        double[][] contextVectors;

        keyVectors = calculateProjectionVectors(inputTokenEmbedding, keyWeights, outputVectorSize);
        queryVectors = calculateProjectionVectors(inputTokenEmbedding, queryWeights, outputVectorSize);
        valueVectors = calculateProjectionVectors(inputTokenEmbedding, valueWeights, outputVectorSize);

        double[][] attentionScores = calculateAttentionScoreMatrix(queryVectors, keyVectors);
        attentionScores = scaleAttentionScores(attentionScores);
        double[][] normalizedAttentionWeights = applySoftmax(attentionScores);
        double[][] hideMask = generateHideMask(inputTokenEmbedding.length);
        double[][] normalizedWeightsAfterHideMask = applyHideMaskAndNormalizeWeights(normalizedAttentionWeights, hideMask);
        // не забыть что во время тренировки отсев включён, а во время обычного запроса выключен
        dropoutMask = dropout.generateDropoutMask(inputTokenEmbedding.length);
        attentionWeights = dropout.applyDropoutMaskAndScale(normalizedWeightsAfterHideMask, dropoutMask);
        contextVectors = calculateContextVectors(valueVectors, attentionWeights);

        return contextVectors;
    }

    public double[][] backpropagation(double[][] errors) {
        clearErrorsMatrix();
        // поменять переменные? вынести переменные наверх в поля inputEmbeddingSize и inputVectorsCount
        double[][] keyErrors = new double[errors.length][outputVectorSize];
        double[][] queryErrors = new double[errors.length][outputVectorSize];
        double[][] valueErrors = new double[errors.length][outputVectorSize];
        double[][] backpropagationErrors = new double[input.length][input[0].length];
        double[][] backpropagationErrorsFromValue = new double[input.length][input[0].length];
        double[][] backpropagationErrorsFromKey = new double[input.length][input[0].length];
        double[][] backpropagationErrorsFromQuery = new double[input.length][input[0].length];
        double[][] attentionWeightsErrors = new double[input.length][input[0].length];
        double[][] attentionScoreErrors = new double[input.length][input[0].length];

        //valueErrors вынести в переменную,как и другие проекционные ошибки
        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < errors[i].length; j++) {
                for (int k = 0; k < attentionWeights.length; k++) {
                    valueErrors[i][j] += errors[k][j] * attentionWeights[k][i];
                }
            }
        }
        for (int i = 0; i < valueErrors.length; i++) {
            for (int j = 0; j < valueErrors[i].length; j++) {
                for (int k = 0; k < input.length; k++) {
                    valueWeightsErrors[i][j] += input[k][i] * valueErrors[k][j];
                }
            }
        }
        for (int i = 0; i < valueErrors.length; i++) {
            for (int j = 0; j < valueWeights.length; j++) {
                for (int k = 0; k < valueErrors[i].length; k++) {
                    backpropagationErrorsFromValue[i][j] += valueErrors[i][k] * valueWeights[j][k];
                }
            }
        }
        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < valueVectors.length; j++) {
                for (int k = 0; k < errors[i].length; k++) {
                    attentionWeightsErrors[i][j] += errors[i][k] * valueVectors[j][k];
                }
            }
        }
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
        for (int i = 0; i < attentionScoreErrors.length; i++) {
            for (int j = 0; j < queryVectors[0].length; j++) {
                for (int k = 0; k < attentionScoreErrors[i].length; k++) {
                    queryErrors[i][j] += attentionScoreErrors[i][k] * keyVectors[k][j];
                }
                queryErrors[i][j] /= Math.sqrt(outputVectorSize);
            }
        }

        for (int i = 0; i < attentionScoreErrors.length; i++) {
            for (int j = 0; j < keyVectors[0].length; j++) {
                for (int k = 0; k < attentionScoreErrors.length; k++) {
                    keyErrors[i][j] += attentionScoreErrors[k][i] * queryVectors[k][j];
                }
                keyErrors[i][j] /= Math.sqrt(32);
            }
        }
        for (int i = 0; i < keyErrors.length; i++) {
            for (int j = 0; j < keyErrors[i].length; j++) {
                for (int k = 0; k < input.length; k++) {
                    keyWeightsErrors[i][j] += input[k][i] * keyErrors[k][j];
                }
            }
        }
        for (int i = 0; i < queryErrors.length; i++) {
            for (int j = 0; j < queryErrors[i].length; j++) {
                for (int k = 0; k < input.length; k++) {
                    queryWeightsErrors[i][j] += input[k][i] * queryErrors[k][j];
                }
            }
        }

        for (int i = 0; i < keyErrors.length; i++) {
            for (int j = 0; j < keyWeights.length; j++) {
                for (int k = 0; k < keyErrors[i].length; k++) {
                    backpropagationErrorsFromKey[i][j] += keyErrors[i][k] * keyWeights[j][k];
                }
            }
        }
        for (int i = 0; i < queryErrors.length; i++) {
            for (int j = 0; j < queryWeights.length; j++) {
                for (int k = 0; k < queryErrors[i].length; k++) {
                    backpropagationErrorsFromQuery[i][j] += queryErrors[i][k] * queryWeights[j][k];
                }
            }
        }

        for (int i = 0; i < backpropagationErrors.length; i++) {
            for (int j = 0; j < backpropagationErrors[i].length; j++) {
                backpropagationErrors[i][j] = backpropagationErrorsFromValue[i][j] + backpropagationErrorsFromQuery[i][j]
                        + backpropagationErrorsFromKey[i][j];
            }
        }
        return backpropagationErrors;
    }


    /**
     * Рассчитывает проекционные (ключи, запросы, значения) вектора
     *
     * @param inputTokenEmbedding последовательность вложений
     * @param weights             весовая матрица проекции
     * @param outputVectorSize    размер выходного вектора
     * @return матрицу проекционных (ключей, запросов, значений) векторов
     */
    private double[][] calculateProjectionVectors(double[][] inputTokenEmbedding, double[][] weights,
                                                  int outputVectorSize) {
        double[][] projectionVectors = new double[inputTokenEmbedding.length][outputVectorSize];

        for (int i = 0; i < inputTokenEmbedding.length; i++) {
            for (int j = 0; j < outputVectorSize; j++) {
                double sum = 0.0;
                for (int k = 0; k < inputTokenEmbedding[i].length; k++) {
                    sum += inputTokenEmbedding[i][k] * weights[k][j];
                }
                projectionVectors[i][j] = sum;
            }
        }
        return projectionVectors;
    }

    /**
     * Вычисляет матрицу контекстных векторов.
     *
     * @param valueVectors               матрица векторов значений
     * @param normalizedAttentionWeights матрица весов внимания после применения маски сокрытия, нормализации значений,
     *                                   применения маски отсева и масштабирования оставшихся значений.
     * @return матрицу контекстных векторов
     */
    private double[][] calculateContextVectors(double[][] valueVectors, double[][] normalizedAttentionWeights) {
        double[][] contextVectors = new double[normalizedAttentionWeights.length][outputVectorSize];

        for (int i = 0; i < normalizedAttentionWeights.length; i++) {
            for (int j = 0; j < outputVectorSize; j++) {
                double sum = 0.0;
                for (int k = 0; k < valueVectors.length; k++) {
                    sum += normalizedAttentionWeights[i][k] * valueVectors[k][j];
                }
                contextVectors[i][j] = sum;
            }
        }
        return contextVectors;
    }

    /**
     * Вычисляет матрицу показателей внимания
     *
     * @param queryVectors вектора для которого вычисляется показатель внимания
     * @param keysVectors  вектора относительно которого вычисляется показатель внимания
     * @return матрицу показателей внимания
     */
    private double[][] calculateAttentionScoreMatrix(double[][] queryVectors, double[][] keysVectors) {
        double[][] attentionScoreMatrix = new double[queryVectors.length][queryVectors.length];
        for (int i = 0; i < queryVectors.length; i++) {
            for (int j = 0; j < keysVectors.length; j++) {
                attentionScoreMatrix[i][j] = calculateAttentionScore(queryVectors[i], keysVectors[j]);
            }
        }
        return attentionScoreMatrix;
    }

    /**
     * Рассчитывает показатель внимания для одного вектора.
     *
     * @param queryVector вектор для которого вычисляется показатель внимания
     * @param keyVector   вектор относительно которого вычисляется показатель внимания
     * @return показатель внимания
     */
    private double calculateAttentionScore(double[] queryVector, double[] keyVector) {
        double attentionScore = 0.0;
        for (int i = 0; i < queryVector.length; i++) {
            attentionScore += queryVector[i] * keyVector[i];
        }
        return attentionScore;
    }

    /**
     * Масштабирует показатели внимания, для того чтобы значения не были слишком большими.
     * Каждый показатель внимания делится на квадратный корень размерности выходного вектора.
     *
     * @param attentionScores матрица показателей внимания.
     * @return матрицу масштабированных показателей внимания
     */
    //можно убрать этот метод и выполнить всё на уровне расчёта матрицы показателей внимания
    //метод сделан для наглядности
    private double[][] scaleAttentionScores(double[][] attentionScores) {
        //можно убрать создание нового массива
        double[][] scaledAttentionsScores = new double[attentionScores.length][attentionScores[0].length];
        for (int i = 0; i < attentionScores.length; i++) {
            for (int j = 0; j < attentionScores[i].length; j++) {
                scaledAttentionsScores[i][j] = attentionScores[i][j] / Math.sqrt(outputVectorSize);
            }
        }
        return scaledAttentionsScores;
    }


    /**
     * Нормализует весовые коэффициенты применяя функцию softmax.
     *
     * @param scaledAttentionScores матрица показателей внимания
     * @return возвращает матрицу весов внимания
     */
    private double[][] applySoftmax(double[][] scaledAttentionScores) {
        double[][] normalizedAttentionWeights = new double[scaledAttentionScores.length][scaledAttentionScores[0].length];
        for (int i = 0; i < scaledAttentionScores.length; i++) {
            normalizedAttentionWeights[i] = softmaxFunction.activate(scaledAttentionScores[i]);
        }
        return normalizedAttentionWeights;
    }

    /**
     * Применяет маску сокрытия к матрице весов внимания, а так же нормализует оставшиеся значения применяя функцию softmax.
     * Отсеянные позиции принимают значение 0.
     *
     * @param attentionWeights матрица весов внимания
     * @param hideMask         маска сокрытия
     * @return возвращает матрицу весов внимания, где значения выше диагонали матрицы отсеяны.
     */
    // можно не возвращать матрицу, а просто модифицировать входную матрицу весов,
    // но тогда надо, чтобы applySoftmax тоже не возвращал матрицу
    private double[][] applyHideMaskAndNormalizeWeights(double[][] attentionWeights, double[][] hideMask) {
        for (int i = 0; i < attentionWeights.length; i++) {
            for (int j = 0; j < attentionWeights[i].length; j++) {
                if (hideMask[i][j] == Double.NEGATIVE_INFINITY) {
                    attentionWeights[i][j] = Double.NEGATIVE_INFINITY;
                }
            }
        }
        double[][] normalizedWeights = applySoftmax(attentionWeights);
        return normalizedWeights;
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
     * Инициализирует матрицы весов
     *
     * @param inputs  количество входных параметров (размер входного вектора)
     * @param outputs количество выходных параметров (размер выходного вектора)
     */
    private void initializeWeightsMatrix(int inputs, int outputs) {
        this.keyWeights = new double[inputs][outputs];
        this.queryWeights = new double[inputs][outputs];
        this.valueWeights = new double[inputs][outputs];
        for (int i = 0; i < keyWeights.length; i++) {
            //to do переделать инициализатор на работу с матрицами
            //костыль, поменял местами inputs и outputs, чтобы размерности были правильные
            keyWeights[i] = weightInitializer.generateWeights(outputs, inputs);
        }

        for (int i = 0; i < queryWeights.length; i++) {
            queryWeights[i] = weightInitializer.generateWeights(outputs, inputs);
        }

        for (int i = 0; i < valueWeights.length; i++) {
            valueWeights[i] = weightInitializer.generateWeights(outputs, inputs);
        }
    }

    public void clearErrorsMatrix() {
        for (double[] keyWeightsError : keyWeightsErrors) {
            Arrays.fill(keyWeightsError, 0);
        }
        for (double[] queryWeightsError : queryWeightsErrors) {
            Arrays.fill(queryWeightsError, 0);
        }
        for (double[] valueWeightsError : valueWeightsErrors) {
            Arrays.fill(valueWeightsError, 0);
        }

    }

    public int getOutputVectorSize() {
        return outputVectorSize;
    }
}

package com.ehipte.neuralnetwork.llm.core.embedding;

import com.ehipte.neuralnetwork.llm.core.Trainable;
import com.ehipte.neuralnetwork.llm.core.parameters.MatrixParameter;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;
import com.ehipte.neuralnetwork.llm.core.weights.NormalInitializer;
import com.ehipte.neuralnetwork.llm.core.weights.WeightInitializer;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Класс отвечающий за создание векторных представлений токенов.
 */
public class Embedding implements Trainable {

    /**
     * Инициализатор весов
     */
    private final WeightInitializer weightInitializer;

    /**
     * Последовательность входящих токенов
     */
    private int[] inputTokens;

    /**
     * Веса вложений
     */
    private final Parameter<double[][]> tokenEmbeddings;

    /**
     * Позиционные веса
     */
    private final Parameter<double[][]> positionEmbeddings;

    /**
     * Размер вложения
     */
    private final int embeddingSize;

    /**
     * Размер словаря токенов
     */
    private final int vocabularySize;

    public Embedding(int vocabularySize, int embeddingSize, int tokenDataSize) {
        this.tokenEmbeddings = new MatrixParameter(new double[vocabularySize][embeddingSize], new double[vocabularySize][embeddingSize]);
        this.positionEmbeddings = new MatrixParameter(new double[tokenDataSize][embeddingSize], new double[tokenDataSize][embeddingSize]);
        this.weightInitializer = new NormalInitializer();
        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;

        initializeEmbeddingWeights(embeddingSize);
    }

    /**
     * Преобразует входную последовательность токенов в её векторное представление
     *
     * @param tokens входящая последовательность токенов
     * @return векторное представление последовательности токенов
     */
    public double[][] forward(int[] tokens) {
        inputTokens = tokens;
        double[][] vectors = new double[tokens.length][];
        for (int i = 0; i < tokens.length; i++) {
            vectors[i] = calculateFinalVector(i, tokens[i], embeddingSize);
        }
        return vectors;
    }

    /**
     * Обратное распространение ошибки
     *
     * @param errors матрица ошибок, пришедшая в слой
     */
    public void backward(double[][] errors) {
        Map<Integer, double[]> accumulatedEmbeddingGradients = accumulateTokenEmbeddingGradients(errors);
        updateGradients(positionEmbeddings, errors);
        updateGradients(tokenEmbeddings, generateEmbeddingGradientsMatrix(accumulatedEmbeddingGradients));
    }

    /**
     * Вычисляет векторное представление последовательности токенов учитывая их позиции
     *
     * @param position      позиция токена
     * @param tokenId       идентификатор токена
     * @param embeddingSize размер векторного представления
     * @return векторное представление последовательности токенов
     */
    private double[] calculateFinalVector(int position, int tokenId, int embeddingSize) {
        double[] finalVector = new double[embeddingSize];
        double[] tokenEmbedding = tokenEmbeddings.getValues()[tokenId];
        double[] positionEmbedding = positionEmbeddings.getValues()[position];
        for (int i = 0; i < tokenEmbedding.length; i++) {
            finalVector[i] = tokenEmbedding[i] + positionEmbedding[i];
        }
        return finalVector;
    }

    /**
     * Генерирует матрицу градиентов, где градиенты рассчитаны для прошедших в прямом направлении токенов, остальные
     * градиенты равны нулю.
     *
     * @param tokenEmbeddingsGradients словарь токен:градиент
     * @return матрицу градиентов
     */
    private double[][] generateEmbeddingGradientsMatrix(Map<Integer, double[]> tokenEmbeddingsGradients) {
        double[][] embeddingGradientMatrix = new double[vocabularySize][embeddingSize];
        for (Map.Entry<Integer, double[]> entry : tokenEmbeddingsGradients.entrySet()) {
            embeddingGradientMatrix[entry.getKey()] = entry.getValue();
        }
        return embeddingGradientMatrix;
    }

    /**
     * Суммирует элементы двух массивов
     *
     * @param firstRow  первый массив
     * @param secondRow второй массив
     * @return результат поэлементного сложения двух массивов
     */
    private double[] sumRows(double[] firstRow, double[] secondRow) {
        double[] sum = new double[firstRow.length];
        for (int i = 0; i < firstRow.length; i++) {
            sum[i] = firstRow[i] + secondRow[i];
        }
        return sum;
    }

    /**
     * Аккумулирует градиент для повторяющихся токенов в последовательности.
     *
     * @param errors ошибки пришедшие на слой
     * @return словарь токен:градиент
     */
    private Map<Integer, double[]> accumulateTokenEmbeddingGradients(double[][] errors) {
        Map<Integer, double[]> tokenEmbeddingsGradients = new HashMap<>();
        for (int i = 0; i < inputTokens.length; i++) {
            if (tokenEmbeddingsGradients.containsKey(inputTokens[i])) {
                tokenEmbeddingsGradients.put(inputTokens[i], sumRows(tokenEmbeddingsGradients.get(inputTokens[i]), errors[i]));
            }
            tokenEmbeddingsGradients.put(inputTokens[i], errors[i]);
        }
        return tokenEmbeddingsGradients;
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
     * Инициализация весов слоя вложения и позиционных весов
     *
     * @param embeddingSize размерность вложения
     */
    private void initializeEmbeddingWeights(int embeddingSize) {
        for (int i = 0; i < tokenEmbeddings.getValues().length; i++) {
            tokenEmbeddings.getValues()[i] = weightInitializer.generateWeights(embeddingSize, 0);
        }
        for (int i = 0; i < positionEmbeddings.getValues().length; i++) {
            positionEmbeddings.getValues()[i] = weightInitializer.generateWeights(embeddingSize, 0);
        }
    }

    @Override
    public List<Parameter<?>> getParameters() {
        return List.of(tokenEmbeddings, positionEmbeddings);
    }

    @Override
    public void clearGradients() {
        for (double[] gradient : tokenEmbeddings.getGradients()) {
            Arrays.fill(gradient, 0);
        }
        for (double[] gradient : positionEmbeddings.getGradients()) {
            Arrays.fill(gradient, 0);
        }
    }
}

package com.ehipte.neuralnetwork.llm.core.transformer.attention;

import com.ehipte.neuralnetwork.llm.core.Trainable;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;

import java.util.ArrayList;
import java.util.List;

/**
 * Класс реализующий многоцелевой механизм самовнимания. Количество целей определяется количеством "голов".
 */
public class MultiHeadAttention implements Trainable {

    private final List<SelfAttention> heads;
    private final int inputVectorSize;

    private MultiHeadAttention(Builder builder) {
        this.heads = builder.heads;
        this.inputVectorSize = builder.inputVectorSize;
    }

    /**
     * Процесс прямого распространения сигнала, использует одноцелевые механизмы самовнимания для получения матриц
     * контекстных векторов, которые соединяет в одну матрицу контекстных векторов.
     *
     * @param inputTokenEmbedding последовательность векторных представлений токенов
     * @param isTraining          булевый флаг, обозначающий тренировочный это запрос или нет.
     * @return матрицу контекстных векторов
     */
    public double[][] forward(double[][] inputTokenEmbedding, boolean isTraining) {
        List<double[][]> vectorsList = new ArrayList<>();
        for (SelfAttention head : heads) {
            vectorsList.add(head.forward(inputTokenEmbedding, isTraining));
        }
        return concatenateVectors(vectorsList, inputTokenEmbedding.length, inputTokenEmbedding[0].length);
    }

    public double[][] backward(double[][] errors) {
        double[][] backpropagationErrors = new double[errors.length][errors[0].length];
        List<double[][]> errorsFromHeads = new ArrayList<>();

        int outputVectorSizeFromHead = heads.getFirst().getOutputVectorSize();
        List<double[][]> errorsMatrixToHeads = splitErrorsMatrixToHeadSize(errors, outputVectorSizeFromHead);
        for (int i = 0; i < heads.size(); i++) {
            errorsFromHeads.add(heads.get(i).backward(errorsMatrixToHeads.get(i)));
        }
        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < inputVectorSize; j++) {
                for (double[][] errorsFromHead : errorsFromHeads) {
                    backpropagationErrors[i][j] += errorsFromHead[i][j];
                }
            }
        }
        return backpropagationErrors;
    }

    /**
     * Построчно соединяет матрицы контекстных векторов полученные от одноцелевых механизмов самовнимания(голов).
     * Использует системный метод System.arraycopy() для конкатенации.
     *
     * @param vectorsFromHeads        лист матриц контекстных векторов полученных от "голов".
     * @param numberOfInputEmbeddings размер входной последовательности токенов
     * @param outputVectorSize        размер выходного (контекстного) вектора
     * @return матрицу контекстных векторов
     */
    private double[][] concatenateVectors(List<double[][]> vectorsFromHeads, int numberOfInputEmbeddings, int outputVectorSize) {
        double[][] contextVectors = new double[numberOfInputEmbeddings][outputVectorSize];
        for (int i = 0; i < vectorsFromHeads.size(); i++) {
            double[][] vectorFromHead = vectorsFromHeads.get(i);
            for (int j = 0; j < vectorFromHead.length; j++) {
                System.arraycopy(vectorFromHead[j], 0, contextVectors[j], i * vectorFromHead[j].length, vectorFromHead[j].length);
            }
        }
        return contextVectors;
    }

    /**
     * Разделяет матрицу входящих ошибок на матрицы ошибок для каждой головы.
     *
     * @param errors                   матрица входящих ошибок
     * @param outputVectorSizeFromHead выходной размер вектора от каждой головы
     * @return лист матриц ошибок для каждой головы.
     */
    private List<double[][]> splitErrorsMatrixToHeadSize(double[][] errors, int outputVectorSizeFromHead) {
        List<double[][]> errorsToHeads = new ArrayList<>();
        for (int i = 0; i < errors[0].length; i += outputVectorSizeFromHead) {
            double[][] errorsToHead = new double[errors.length][outputVectorSizeFromHead];
            for (int j = i, k = 0; j < i + outputVectorSizeFromHead; j++, k++) {
                for (int l = 0; l < errors.length; l++) {
                    errorsToHead[l][k] = errors[l][j];
                }
            }
            errorsToHeads.add(errorsToHead);
        }
        return errorsToHeads;
    }


    public static MultiHeadAttention.Builder builder() {
        return new MultiHeadAttention.Builder();
    }

    @Override
    public List<Parameter<?>> getParameters() {
        List<Parameter<?>> parameters = new ArrayList<>();
        for (SelfAttention head : heads) {
            parameters.addAll(head.getParameters());
        }
        return parameters;
    }

    @Override
    public void clearGradients() {
        for (SelfAttention head : heads) {
            head.clearGradients();
        }
    }

    public static class Builder {

        private final List<SelfAttention> heads = new ArrayList<>();
        private int inputVectorsCount;
        private int inputVectorSize;
        private double dropoutRate;
        private int headsCount;


        public Builder inputVectorsCount(int inputVectorsCount) {
            this.inputVectorsCount = inputVectorsCount;
            return this;
        }

        public Builder inputVectorSize(int inputVectorSize) {
            this.inputVectorSize = inputVectorSize;
            return this;
        }

        public Builder headsCount(int headsCount) {
            this.headsCount = headsCount;
            return this;
        }

        public Builder dropoutRate(double dropoutRate) {
            this.dropoutRate = dropoutRate;
            return this;
        }

        public MultiHeadAttention build() {
            if (headsCount < 2) {
                throw new IllegalArgumentException("В многоцелевом механизме внимания должно быть минимум 2 цели.");
            }
            if (inputVectorSize <= 0) {
                throw new IllegalArgumentException("Размер входного вложения должен быть больше 0");
            }
            if (inputVectorSize % headsCount != 0) {
                throw new IllegalStateException("Невозможно нацело разделить входной вектор на количество целей.");
            }
            if (inputVectorsCount <= 0) {
                throw new IllegalArgumentException("Количество входных вложений должно быть больше 0");
            }
            if (dropoutRate < 0) {
                throw new IllegalArgumentException("Коэффициент отсева не может быть отрицательным числом.");
            }
            for (int i = 0; i < headsCount; i++) {
                SelfAttention head = new SelfAttention(
                        inputVectorSize,
                        inputVectorSize / headsCount,
                        dropoutRate
                );
                this.heads.add(head);
            }
            return new MultiHeadAttention(this);
        }
    }
}

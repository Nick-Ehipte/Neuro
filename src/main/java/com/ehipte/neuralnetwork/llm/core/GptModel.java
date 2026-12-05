package com.ehipte.neuralnetwork.llm.core;


import com.ehipte.neuralnetwork.llm.core.activation.SoftmaxActivationFunction;
import com.ehipte.neuralnetwork.llm.core.embedding.Embedding;
import com.ehipte.neuralnetwork.llm.core.ffn.LinearLayer;
import com.ehipte.neuralnetwork.llm.core.loss.CrossEntropyLossFunction;
import com.ehipte.neuralnetwork.llm.core.optimizer.AdamW;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;
import com.ehipte.neuralnetwork.llm.core.tokenize.DatasetPreprocessor;
import com.ehipte.neuralnetwork.llm.core.tokenize.Tokenizer;
import com.ehipte.neuralnetwork.llm.core.tokenize.model.TrainingExample;
import com.ehipte.neuralnetwork.llm.core.transformer.Dropout;
import com.ehipte.neuralnetwork.llm.core.transformer.LayerNormalizer;
import com.ehipte.neuralnetwork.llm.core.transformer.TransformerBlock;

import java.util.ArrayList;
import java.util.List;

/**
 * Класс представляющий собой LLM.
 */
public class GptModel {

    private final Tokenizer tokenizer;
    private final DatasetPreprocessor datasetPreprocessor;
    private final Embedding embedding;
    private final Dropout dropout;
    private final List<TransformerBlock> transformers;
    private final LayerNormalizer layerNormalizer;
    private final LinearLayer finalLayer;
    private final ContextManager contextManager;
    private final SoftmaxActivationFunction softmaxFunction;
    private final CrossEntropyLossFunction lossFunction;
    private final AdamW adamW;
    private double[][] dropoutMask;
    //to do Задавать извне? через конструктор? должен быть final?
    private final int maxNewTokens = 32;
    private double learningRate;
    //to do Задавать извне? через конструктор?
    private int topK;
    //to do Задавать извне? через конструктор?
    private double temperature;

    private GptModel(
            Tokenizer tokenizer,
            DatasetPreprocessor datasetPreprocessor,
            Embedding embedding, Dropout dropout,
            List<TransformerBlock> transformers,
            LayerNormalizer layerNormalizer,
            LinearLayer finalLayer,
            ContextManager contextManager,
            SoftmaxActivationFunction softmaxFunction,
            CrossEntropyLossFunction lossFunction,
            AdamW adamW,
            double learningRate,
            int topK,
            double temperature
    ) {
        this.tokenizer = tokenizer;
        this.datasetPreprocessor = datasetPreprocessor;
        this.embedding = embedding;
        this.dropout = dropout;
        this.transformers = transformers;
        this.layerNormalizer = layerNormalizer;
        this.finalLayer = finalLayer;
        this.contextManager = contextManager;
        this.softmaxFunction = softmaxFunction;
        this.lossFunction = lossFunction;
        this.adamW = adamW;
        this.learningRate = learningRate;
        this.topK = topK;
        this.temperature = temperature;
    }

    public static Builder builder() {
        return new Builder();
    }

    public void train(String inputText) {
        List<Integer> encoded = tokenizer.encode(inputText);
        List<TrainingExample> trainingData = datasetPreprocessor.getTrainingData(encoded);
        double loss = 0.0;
        for (TrainingExample trainingExample : trainingData) {
            List<Integer> collected = new ArrayList<>();
            for (int i = 0; i < trainingExample.inputTokens().length; i++) {
                collected.add(trainingExample.inputTokens()[i]);
            }
            double[][] forwarded = forward(collected, true);
            double[][] errors = calculateErrors(forwarded, trainingExample.targetTokens());
            loss += calculateLoss(forwarded, trainingExample.targetTokens());
            backward(errors);
            adamW.step();
        }
        System.out.println(loss / trainingData.size());
    }

    /**
     * Генерирует ответ согласно контекста запроса.
     *
     * @param inputText запрос в виде строки
     * @return ответ в виде строки
     */
    public String query(String inputText) {
        List<Integer> context = tokenizer.encode(inputText);
        List<Integer> output = new ArrayList<>();
        for (int j = 0; j < maxNewTokens; j++) {
            double[][] logits = forward(contextManager.processContext(context), false);
            double[] last = logits[logits.length - 1];
            int index = calculateTokenIndex(last);
            context.add(index);
            output.add(index);
        }
        return tokenizer.decode(output);
    }

    /**
     * Распространение сигнала по LLM
     *
     * @param context    Контекст запроса, представляющий собой последовательность токенов. Не может быть длиннее maxLength.
     * @param isTraining булевый флаг, обозначающий тренировочный это запрос или нет.
     * @return возвращает матрицу логитов
     */
    private double[][] forward(List<Integer> context, boolean isTraining) {
        //to do тут не нужен лист, нужен просто массив
        List<int[]> tokensData = datasetPreprocessor.getTokensData(context);
        double[][] logits = embedding.forward(tokensData.getLast());
        if (isTraining) {
            dropoutMask = dropout.generateDropoutMask(logits.length, logits[0].length);
            logits = dropout.applyDropoutMaskAndScale(logits, dropoutMask);
        }
        for (TransformerBlock transformer : transformers) {
            logits = transformer.forward(logits, isTraining);
        }
        logits = layerNormalizer.forward(logits);
        logits = finalLayer.forward(logits);
        return logits;
    }

    /**
     * Обратное распространение сигнала
     *
     * @param errors матрица ошибок
     */
    public void backward(double[][] errors) {
        errors = finalLayer.backward(errors);
        double[][] backpropagation = layerNormalizer.backward(errors);
        for (TransformerBlock transformer : transformers) {
            backpropagation = transformer.backward(backpropagation);
        }
        backpropagation = dropout.applyDropoutMaskAndScale(backpropagation, dropoutMask);
        embedding.backward(backpropagation);
    }

    private double calculateLoss(double[][] logits, int[] targetTokens) {
        double loss = 0.0;
        double[][] probabilities = new double[logits.length][];
        for (int i = 0; i < logits.length; i++) {
            probabilities[i] = softmaxFunction.activate(logits[i]);
        }
        for (int i = 0; i < probabilities.length; i++) {
            loss += lossFunction.calculateLoss(probabilities[i][targetTokens[i]]);
        }
        return loss / logits.length;
    }

    public TopKLogits applyTopK(double[] logits) {
        double[] topKLogits = new double[topK];
        int[] indexes = new int[topK];

        for (int i = 0, j = 0; i < logits.length; i++) {
            if (j == 0) {
                topKLogits[j] = logits[i];
                indexes[j] = i;
                j++;
            } else if (j < topK) {
                topKLogits[j] = logits[i];
                indexes[j] = i;
                int parentIndex = (j - 1) / 2;
                int indexTopK = j;
                while (topKLogits[indexTopK] < topKLogits[parentIndex]) {
                    swapElements(topKLogits, indexes, indexTopK, parentIndex);
                    indexTopK = parentIndex;
                    parentIndex = (indexTopK - 1) / 2;
                }
                j++;
            } else {
                if (logits[i] > topKLogits[0]) {
                    topKLogits[0] = logits[i];
                    indexes[0] = i;

                    int indexTopK = 0;
                    int childIndex;
                    int firstChildIndex = 1;
                    int secondChildIndex = 2;

                    if (firstChildIndex >= topK) {
                        continue;
                    }

                    if (secondChildIndex == topK) {
                        childIndex = firstChildIndex;
                    } else if (topKLogits[firstChildIndex] <= topKLogits[secondChildIndex]) {
                        childIndex = firstChildIndex;
                    } else {
                        childIndex = secondChildIndex;
                    }

                    while (topKLogits[indexTopK] > topKLogits[childIndex]) {
                        swapElements(topKLogits, indexes, indexTopK, childIndex);
                        indexTopK = childIndex;
                        firstChildIndex = indexTopK * 2 + 1;
                        secondChildIndex = indexTopK * 2 + 2;

                        if (firstChildIndex >= topK) {
                            break;
                        }

                        if (secondChildIndex >= topK) {
                            childIndex = firstChildIndex;
                        } else if (topKLogits[firstChildIndex] <= topKLogits[secondChildIndex]) {
                            childIndex = firstChildIndex;
                        } else {
                            childIndex = secondChildIndex;
                        }
                    }
                }
            }
        }
        return new TopKLogits(topKLogits, indexes);
    }

    private void swapElements(double[] topKLogits, int[] indexes, int firstIndex, int secondIndex) {
        double logit = topKLogits[secondIndex];
        int index = indexes[secondIndex];
        topKLogits[secondIndex] = topKLogits[firstIndex];
        indexes[secondIndex] = indexes[firstIndex];
        topKLogits[firstIndex] = logit;
        indexes[firstIndex] = index;
    }

    private int calculateTokenIndex(double[] logits) {
        if (temperature <= 0.0) {
            int bestIndex = 0;
            for (int i = 1; i < logits.length; i++) {
                if (logits[i] > logits[bestIndex]) {
                    bestIndex = i;
                }
            }
            return bestIndex;
        }
        TopKLogits topKLogits = null;
        if (topK < logits.length && topK > 0) {
            topKLogits = applyTopK(logits);
            logits = topKLogits.logits();
        }
        double maxLogit = Double.NEGATIVE_INFINITY;
        for (double logit : logits) {
            maxLogit = Math.max(maxLogit, logit);
        }

        double[] probabilities = new double[logits.length];
        double sum = 0.0;
        for (int i = 0; i < logits.length; i++) {
            probabilities[i] = Math.exp(
                    (logits[i] - maxLogit) / temperature
            );
            sum += probabilities[i];
        }

        double randomValue = Math.random() * sum;
        double cumulative = 0.0;
        int returnIndex = 0;
        for (int i = 0; i < probabilities.length; i++) {
            cumulative += probabilities[i];
            if (randomValue < cumulative) {
                returnIndex = i;
                break;
            }
        }
        if (topKLogits != null) {
            return topKLogits.indexes()[returnIndex];
        }
        return returnIndex;
    }

    /**
     * Вычисляет матрицу ошибок
     *
     * @param logits       матрица логитов токенов
     * @param targetTokens таргетная последовательность токенов
     * @return матрицу ошибок
     */
    private double[][] calculateErrors(double[][] logits, int[] targetTokens) {
        double[][] probabilities = new double[logits.length][];
        for (int i = 0; i < logits.length; i++) {
            probabilities[i] = softmaxFunction.activate(logits[i]);
        }
        double[][] errors = new double[probabilities.length][];
        for (int i = 0; i < probabilities.length; i++) {
            errors[i] = lossFunction.calculateErrors(probabilities[i], targetTokens[i]);
        }

        for (int i = 0; i < errors.length; i++) {
            for (int j = 0; j < errors[i].length; j++) {
                errors[i][j] = errors[i][j] / probabilities.length;
            }
        }
        return errors;
    }

    public static class Builder {

        private int transformersBlockCount;
        private int vocabularySize;
        private int modelDimension;
        private int inputVectorsCount;
        private double dropoutRate = 0.1;
        private int headsCount = 4;
        private int ffnExpansionFactor = 4;
        private int stride;
        private double learningRate = 3e-4;
        private int topK;
        private double temperature;
        private double beta1 = 0.9;
        private double beta2 = 0.95;
        private double weightDecay = 0.1;

        public Builder transformersBlockCount(int transformersBlockCount) {
            this.transformersBlockCount = transformersBlockCount;
            return this;
        }

        public Builder vocabularySize(int vocabularySize) {
            if (vocabularySize <= 0) {
                throw new IllegalArgumentException("Размер словаря токенов должен быть больше 0");
            }
            this.vocabularySize = vocabularySize;
            return this;
        }

        public Builder modelDimension(int modelDimension) {
            if (modelDimension <= 0) {
                throw new IllegalArgumentException("Размер вектора должен быть больше 0");
            }
            this.modelDimension = modelDimension;
            return this;
        }

        public Builder inputVectorsCount(int inputVectorsCount) {
            if (inputVectorsCount <= 0) {
                throw new IllegalArgumentException("Размер последовательности векторов должен быть больше 0");
            }
            this.inputVectorsCount = inputVectorsCount;
            return this;
        }

        public Builder dropoutRate(double dropoutRate) {
            this.dropoutRate = dropoutRate;
            return this;
        }

        public Builder headsCount(int headsCount) {
            if (ffnExpansionFactor <= 0) {
                throw new IllegalArgumentException("Количество 'голов' в многоцелевом механизме самовнимания должно быть больше 0");
            }
            this.headsCount = headsCount;
            return this;
        }

        public Builder ffnExpansionFactor(int ffnExpansionFactor) {
            if (ffnExpansionFactor <= 0) {
                throw new IllegalArgumentException("Коэффициент расширения FFN должен быть больше 0");
            }
            this.ffnExpansionFactor = ffnExpansionFactor;
            return this;
        }

        public Builder stride(int stride) {
            if (stride <= 0) {
                throw new IllegalArgumentException("Смещение должно быть больше 0");
            }
            this.stride = stride;
            return this;
        }

        public Builder learningRate(double learningRate) {
            if (learningRate <= 0) {
                throw new IllegalArgumentException("Коэффициент обучения должен быть больше 0");
            }
            this.learningRate = learningRate;
            return this;
        }

        public Builder topK(int topK) {
            if (topK < 0) {
                throw new IllegalArgumentException("Параметр topK не может быть отрицательным числом");
            }
            this.topK = topK;
            return this;
        }

        public Builder temperature(double temperature) {
            if (temperature < 0) {
                throw new IllegalArgumentException("'Температура' языковой модели не может быть отрицательным числом");
            }
            this.temperature = temperature;
            return this;
        }

        public Builder beta1(double beta1) {
            if (beta1 < 0) {
                throw new IllegalArgumentException("Параметр 'beta1' не может быть отрицательным числом");
            }
            this.beta1 = beta1;
            return this;
        }

        public Builder beta2(double beta2) {
            if (beta2 < 0) {
                throw new IllegalArgumentException("Параметр 'beta2' не может быть отрицательным числом");
            }
            this.beta2 = beta2;
            return this;
        }

        public Builder weightDecay(double weightDecay) {
            if (weightDecay < 0) {
                throw new IllegalArgumentException("Коэффициент затухания весов не может быть отрицательным числом");
            }
            this.weightDecay = weightDecay;
            return this;
        }

        public GptModel build() {
            if (topK > vocabularySize) {
                topK = vocabularySize;
                //log.warn("Параметр topK больше заданного словаря");
            }
            if (stride == 0) {
                stride = inputVectorsCount;
                //log.warn("Параметр смещения при формировании тренировочных данных не был задан");
            }
            //to do добавить проверки!
            Tokenizer tokenizer = new Tokenizer();
            DatasetPreprocessor datasetPreprocessor = new DatasetPreprocessor(inputVectorsCount, stride);
            Embedding embedding = new Embedding(vocabularySize, modelDimension, inputVectorsCount);
            Dropout dropout = new Dropout(dropoutRate);
            LayerNormalizer layerNormalizer = new LayerNormalizer(modelDimension, inputVectorsCount);
            LinearLayer finalLayer = new LinearLayer(modelDimension, vocabularySize);
            List<TransformerBlock> transformerBlocks = new ArrayList<>();
            for (int i = 0; i < transformersBlockCount; i++) {
                transformerBlocks.add(
                        TransformerBlock.builder()
                                .headsCount(headsCount)
                                .dropoutRate(dropoutRate)
                                .ffnExpansionFactor(ffnExpansionFactor)
                                .inputVectorsCount(inputVectorsCount)
                                .modelDimension(modelDimension)
                                .build()
                );
            }
            ContextManager contextManager = new ContextManager(inputVectorsCount);
            SoftmaxActivationFunction softmaxFunction = new SoftmaxActivationFunction();
            CrossEntropyLossFunction lossFunction = new CrossEntropyLossFunction();

            List<Parameter<?>> parameters = new ArrayList<>();
            parameters.addAll(embedding.getParameters());
            for (TransformerBlock transformer : transformerBlocks) {
                parameters.addAll(transformer.getParameters());
            }
            parameters.addAll(layerNormalizer.getParameters());
            parameters.addAll(finalLayer.getParameters());

            AdamW adamW = AdamW.builder()
                    .parameters(parameters)
                    .beta1(beta1)
                    .beta2(beta2)
                    .learningRate(learningRate)
                    .weightDecay(weightDecay)
                    .build();

            return new GptModel(
                    tokenizer,
                    datasetPreprocessor,
                    embedding,
                    dropout,
                    transformerBlocks,
                    layerNormalizer,
                    finalLayer,
                    contextManager,
                    softmaxFunction,
                    lossFunction,
                    adamW,
                    learningRate,
                    topK,
                    temperature
            );
        }
    }

    public void setTopK(int topK) {
        this.topK = topK;
    }

    public void setTemperature(double temperature) {
        this.temperature = temperature;
    }

    public Tokenizer getTokenizer() {
        return tokenizer;
    }
}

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
import lombok.extern.slf4j.Slf4j;

import java.util.ArrayList;
import java.util.List;

/**
 * Класс представляющий собой LLM.
 */
@Slf4j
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
    private final GptModelConfig gptModelConfig;
    private final TrainingModelConfig trainingModelConfig;
    private double[][] dropoutMask;
    //to do Задавать извне? через конструктор?
    private int maxNewTokens = 32;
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
            GptModelConfig gptModelConfig,
            TrainingModelConfig trainingModelConfig,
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
        this.gptModelConfig = gptModelConfig;
        this.trainingModelConfig = trainingModelConfig;
        this.topK = topK;
        this.temperature = temperature;
    }

    public static Builder builder() {
        return new Builder();
    }

    public void train(String inputText, int batchSize, int stride) {
        List<Integer> encoded = tokenizer.encode(inputText);
        List<TrainingExample> trainingData = datasetPreprocessor.getTrainingData(encoded, stride);
        if (batchSize >= trainingData.size()) {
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
            }
            adamW.step(trainingData.size());
            clearGradients();
            System.out.println(loss / trainingData.size());
        } else {
            for (int i = 0; i + batchSize <= trainingData.size(); i += batchSize) {
                double loss = 0.0;
                for (int j = 0; j < batchSize; j++) {
                    List<Integer> collected = new ArrayList<>();
                    TrainingExample trainingExample = trainingData.get(i + j);
                    for (int k = 0; k < trainingExample.inputTokens().length; k++) {
                        collected.add(trainingExample.inputTokens()[k]);
                    }
                    double[][] forwarded = forward(collected, true);
                    double[][] errors = calculateErrors(forwarded, trainingExample.targetTokens());
                    loss += calculateLoss(forwarded, trainingExample.targetTokens());
                    backward(errors);
                }
                adamW.step(batchSize);
                clearGradients();
                System.out.println(loss / batchSize);
            }
        }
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
        double[][] logits = embedding.forward(datasetPreprocessor.getTokensData(context));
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
                ;
            }
        }
        return errors;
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

    private void clearGradients() {
        embedding.clearGradients();
        for (TransformerBlock transformer : transformers) {
            transformer.clearGradients();
        }
        layerNormalizer.clearGradients();
        finalLayer.clearGradients();
    }

    public static class Builder {

        private int transformersBlockCount;
        private int vocabularySize;
        private int modelDimension;
        private int inputVectorsCount;
        private double dropoutRate = 0.1;
        private int headsCount;
        private int ffnExpansionFactor = 4;
        private double learningRate = 3e-4;
        private int topK;
        private double temperature;
        private double beta1 = 0.9;
        private double beta2 = 0.95;
        private double weightDecay = 0.1;
        private long step = 1;
        private Tokenizer tokenizer;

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

        public Builder step(long step) {
            if (step <= 0) {
                throw new IllegalArgumentException("Шаг оптимизатора не может быть меньше 1");
            }
            this.step = step;
            return this;
        }

        public Builder tokenizer(Tokenizer tokenizer) {
            if (tokenizer.getVocabulary() == null) {
                throw new IllegalArgumentException("Не задан словарь токенов.");
            }
            if (tokenizer.getMergeRanks() == null) {
                throw new IllegalArgumentException("Не задан словарь рангов слияния.");
            }
            this.tokenizer = tokenizer;
            return this;
        }

        public GptModel build() {
            if (topK > vocabularySize) {
                topK = vocabularySize;
                log.warn("Параметр topK больше заданного словаря");
            }
            //to do добавить проверки!
            if (vocabularySize == 0) {
                throw new IllegalArgumentException("Не задан размер словаря токенов.");
            }
            Tokenizer tokenizer;
            if (this.tokenizer != null) {
                if (this.tokenizer.getVocabulary().size() != vocabularySize) {
                    throw new IllegalArgumentException("Несовпадение существующего словаря токенов и заданной величины словаря токенов");
                }
                tokenizer = this.tokenizer;
            } else {
                tokenizer = new Tokenizer(vocabularySize);
            }
            DatasetPreprocessor datasetPreprocessor = new DatasetPreprocessor(inputVectorsCount);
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

            GptModelConfig modelConfig = new GptModelConfig(
                    vocabularySize,
                    inputVectorsCount,
                    modelDimension,
                    transformersBlockCount,
                    headsCount,
                    ffnExpansionFactor
            );

            TrainingModelConfig trainingConfig = new TrainingModelConfig(
                    beta1,
                    beta2,
                    learningRate,
                    weightDecay,
                    dropoutRate
            );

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
                    .step(step)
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
                    modelConfig,
                    trainingConfig,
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

    public AdamW getAdamW() {
        return adamW;
    }

    public GptModelConfig getGptModelConfig() {
        return gptModelConfig;
    }

    public TrainingModelConfig getTrainingModelConfig() {
        return trainingModelConfig;
    }
}

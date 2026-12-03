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
    private int topK = 50;
    //to do Задавать извне? через конструктор?
    private double temperature = 0.1;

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
            //to do использовать температуру и topK
            int indexMax = calculateIndexWithMaxFrequency(last);
            context.add(indexMax);
            output.add(indexMax);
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

    public void backward(double[][] errors) {
        double[][] intermediateErrors = finalLayer.backward(errors);
        double[][] backpropagation = layerNormalizer.backward(intermediateErrors);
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

    /**
     * Вычисляет индекс с логита с максимальной вероятностью.
     *
     * @param vector входной вектор
     * @return индекс с логита с максимальной вероятностью
     */
    private int calculateIndexWithMaxFrequency(double[] vector) {
        int indexMax = 0;
        for (int i = 0; i < vector.length; i++) {
            if (vector[i] > vector[indexMax]) {
                indexMax = i;
            }
        }
        return indexMax;
    }


    public static class Builder {

        private int transformersBlockCount = 24;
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
            this.vocabularySize = vocabularySize;
            return this;
        }

        public Builder modelDimension(int modelDimension) {
            this.modelDimension = modelDimension;
            return this;
        }

        public Builder inputVectorsCount(int inputVectorsCount) {
            this.inputVectorsCount = inputVectorsCount;
            return this;
        }

        public Builder dropoutRate(double dropoutRate) {
            this.dropoutRate = dropoutRate;
            return this;
        }

        public Builder headsCount(int headsCount) {
            this.headsCount = headsCount;
            return this;
        }

        public Builder ffnExpansionFactor(int ffnExpansionFactor) {
            this.ffnExpansionFactor = ffnExpansionFactor;
            return this;
        }

        public Builder stride(int stride) {
            this.stride = stride;
            return this;
        }

        public Builder learningRate(double learningRate) {
            this.learningRate = learningRate;
            return this;
        }

        public Builder topK(int topK) {
            this.topK = topK;
            return this;
        }

        public Builder temperature(double temperature) {
            this.temperature = temperature;
            return this;
        }

        public Builder beta1(double beta1) {
            this.beta1 = beta1;
            return this;
        }

        public Builder beta2(double beta2) {
            this.beta2 = beta2;
            return this;
        }

        public Builder weightDecay(double weightDecay) {
            this.weightDecay = weightDecay;
            return this;
        }

        public GptModel build() {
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

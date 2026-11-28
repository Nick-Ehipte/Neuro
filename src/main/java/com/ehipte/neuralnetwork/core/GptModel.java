package com.ehipte.neuralnetwork.core;


import com.ehipte.neuralnetwork.activation.SoftmaxActivationFunction;
import com.ehipte.neuralnetwork.loss.CrossEntropyLossFunctionForLLM;
import com.ehipte.neuralnetwork.tokenize.DatasetPreprocessor;
import com.ehipte.neuralnetwork.tokenize.Tokenizer;
import com.ehipte.neuralnetwork.tokenize.model.TrainingExample;
import com.ehipte.neuralnetwork.transformer.Dropout;
import com.ehipte.neuralnetwork.transformer.LayerNormalizer;
import com.ehipte.neuralnetwork.transformer.TransformerBlock;
import com.ehipte.neuralnetwork.vectorize.VectorizeService;

import java.util.ArrayList;
import java.util.List;

/**
 * Класс представляющий собой LLM.
 */
public class GptModel {

    private final Tokenizer tokenizer;
    private final DatasetPreprocessor datasetPreprocessor;
    private final VectorizeService vectorizeService;
    private final Dropout dropout;
    private final List<TransformerBlock> transformers;
    private final LayerNormalizer layerNormalizer;
    private final LinearLayer finalLayer;
    private final ContextManager contextManager;
    private final SoftmaxActivationFunction softmaxFunction;
    private final CrossEntropyLossFunctionForLLM lossFunction;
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
            VectorizeService vectorizeService, Dropout dropout,
            List<TransformerBlock> transformers,
            LayerNormalizer layerNormalizer,
            LinearLayer finalLayer,
            ContextManager contextManager,
            SoftmaxActivationFunction softmaxFunction,
            CrossEntropyLossFunctionForLLM lossFunction,
            double learningRate,
            int topK,
            double temperature
    ) {
        this.tokenizer = tokenizer;
        this.datasetPreprocessor = datasetPreprocessor;
        this.vectorizeService = vectorizeService;
        this.dropout = dropout;
        this.transformers = transformers;
        this.layerNormalizer = layerNormalizer;
        this.finalLayer = finalLayer;
        this.contextManager = contextManager;
        this.softmaxFunction = softmaxFunction;
        this.lossFunction = lossFunction;
        this.learningRate = learningRate;
        this.topK = topK;
        this.temperature = temperature;
    }

    public static Builder builder() {
        return new Builder();
    }

    //to do логика неверна - исправить
    public double[][] train(String inputText) {
        double[][] output = new double[tokenizer.getVocabulary().size()][];
        List<Integer> encoded = tokenizer.encode(inputText);
        List<TrainingExample> trainingData = datasetPreprocessor.getTrainingData(encoded);
        List<Integer> collected = new ArrayList<>();
        for (int i = 0; i < trainingData.getFirst().inputTokens().length; i++) {
            collected.add(trainingData.getFirst().inputTokens()[i]);
        }
        double[][] forwarded = forward(collected);
        double[][] errors = calculateErrors(forwarded, trainingData.getFirst().targetTokens());
        backpropagationErrors(errors);

//        List<int[]> tokensData = datasetPreprocessor.getTokensData(encoded);
//        List<double[][]> vectors = new ArrayList<>();
//        for (int[] integers : tokensData) {
//            vectors.add(vectorizeService.generateVectors(integers));
//        }
//        vectors.replaceAll(doubles -> dropout.applyDropoutMaskAndScale(doubles, dropout.generateDropoutMask(doubles.length)));
//        List<double[][]> outputVectors = new ArrayList<>();
//        for (double[][] vector : vectors) {
//            double[][] outputVector = vector;
//            for (TransformerBlock transformer : transformers) {
//                outputVector = transformer.forward(outputVector);
//            }
//            outputVectors.add(outputVector);
//        }
//        outputVectors.replaceAll(layerNormalizer::normalize);
//        outputVectors.replaceAll(doubles -> processVectorsByLinearLayer(finalLayer, doubles));

        return output;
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
            double[][] logits = forward(contextManager.processContext(context));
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
     * @param context Контекст запроса, представляющий собой последовательность токенов. Не может быть длиннее maxLength.
     * @return возвращает матрицу логитов
     */
    private double[][] forward(List<Integer> context) {
        // тут не нужен лист, нужен просто массив
        List<int[]> tokensData = datasetPreprocessor.getTokensData(context);
        double[][] logits = vectorizeService.generateVectors(tokensData.getLast());
        dropoutMask = dropout.generateDropoutMask(logits.length);
        logits = dropout.applyDropoutMaskAndScale(logits, dropoutMask);
        for (TransformerBlock transformer : transformers) {
            logits = transformer.forward(logits);
        }
        logits = layerNormalizer.normalize(logits);
        logits = processVectorsByLinearLayer(finalLayer, logits);
        return logits;
    }

    public void backpropagationErrors(double[][] errors) {
        //пока так,но вообще ffn должен возвращать матрицу
        double[][] intermediateErrors = new double[errors.length][];

        for (int i = 0; i < errors.length; i++) {
            intermediateErrors[i] = finalLayer.calculateOutputLinearInputError(errors[i]);
        }
        double[][] backpropagation = layerNormalizer.backpropagation(intermediateErrors);
        for (TransformerBlock transformer : transformers) {
            backpropagation = transformer.backpropagation(backpropagation);
        }
        backpropagation = dropout.applyDropoutMaskAndScale(backpropagation, dropoutMask);
        vectorizeService.backpropagation(backpropagation);
        System.out.println("End.");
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
     * Распространение выходных векторов через финальный линейный слой(преобразование векторов в логиты).
     * Количество нейронов в слое = размер словаря.
     *
     * @param layer   финальный линейный слой
     * @param vectors последовательность векторов
     * @return матрицу логитов
     */
    private double[][] processVectorsByLinearLayer(LinearLayer layer, double[][] vectors) {
        double[][] output = new double[vectors.length][];
        for (int i = 0; i < vectors.length; i++) {
            output[i] = layer.propagationSignal(vectors[i]);
        }
        return output;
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

        private int transformersBlockCount;
        private int vocabularySize;
        private int modelDimension;
        private int inputVectorsCount;
        private double dropoutRate;
        private int headsCount;
        private int ffnExpansionFactor;
        private int stride;
        private double learningRate;
        private int topK;
        private double temperature;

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


        public GptModel build() {
            //to do добавить проверки!
            Tokenizer tokenizer = new Tokenizer();
            DatasetPreprocessor datasetPreprocessor = new DatasetPreprocessor(inputVectorsCount, stride);
            VectorizeService vectorizeService = new VectorizeService(vocabularySize, modelDimension, inputVectorsCount);
            Dropout dropout = new Dropout(dropoutRate);
            LayerNormalizer layerNormalizer = new LayerNormalizer(modelDimension, inputVectorsCount);
            //надо ли ему флаг, что он последний слой?
            LinearLayer finalLayer = new LinearLayer(vocabularySize, modelDimension);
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
            CrossEntropyLossFunctionForLLM lossFunction = new CrossEntropyLossFunctionForLLM();

            return new GptModel(
                    tokenizer,
                    datasetPreprocessor,
                    vectorizeService,
                    dropout,
                    transformerBlocks,
                    layerNormalizer,
                    finalLayer,
                    contextManager,
                    softmaxFunction,
                    lossFunction,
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

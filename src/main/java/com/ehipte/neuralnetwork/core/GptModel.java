package com.ehipte.neuralnetwork.core;


import com.ehipte.neuralnetwork.tokenize.DatasetPreprocessor;
import com.ehipte.neuralnetwork.tokenize.Tokenizer;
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

    private GptModel(Tokenizer tokenizer,
                     DatasetPreprocessor datasetPreprocessor,
                     VectorizeService vectorizeService, Dropout dropout,
                     List<TransformerBlock> transformers,
                     LayerNormalizer layerNormalizer,
                     LinearLayer finalLayer) {
        this.tokenizer = tokenizer;
        this.datasetPreprocessor = datasetPreprocessor;
        this.vectorizeService = vectorizeService;
        this.dropout = dropout;
        this.transformers = transformers;
        this.layerNormalizer = layerNormalizer;
        this.finalLayer = finalLayer;
    }

    public static Builder builder() {
        return new Builder();
    }

    //логика неверна - исправить
    public double[][] train(String inputText) {
        double[][] output = new double[tokenizer.getVocabulary().size()][];
        List<Integer> encoded = tokenizer.encode(inputText);
        List<int[]> tokensData = datasetPreprocessor.getTokensData(encoded);
        List<double[][]> vectors = new ArrayList<>();
        for (int[] integers : tokensData) {
            vectors.add(vectorizeService.generateVectors(integers));
        }
        vectors.replaceAll(doubles -> dropout.applyDropoutMaskAndScale(doubles, dropout.generateDropoutMask(doubles.length)));
        List<double[][]> outputVectors = new ArrayList<>();
        for (double[][] vector : vectors) {
            double[][] outputVector = vector;
            for (TransformerBlock transformer : transformers) {
                outputVector = transformer.forward(outputVector);
            }
            outputVectors.add(outputVector);
        }
        outputVectors.replaceAll(layerNormalizer::normalize);
        outputVectors.replaceAll(doubles -> processVectorsByLinearLayer(finalLayer, doubles));

        return output;
    }

    public String query(String inputText) {
        int maxNewTokens = 6;
        List<Integer> encoded = tokenizer.encode(inputText);
        for (int j = 0; j < maxNewTokens; j++) {
            double[][] last = forward(encoded);
            double[] vector = last[last.length - 1];
            int indexMax = 0;
            for (int i = 0; i < vector.length; i++) {
                if (vector[i] > vector[indexMax]) {
                    indexMax = i;
                }
            }
            encoded.add(indexMax);
        }
        return tokenizer.decode(encoded);
    }


    public double[][] forward(List<Integer> encoded) {
        List<int[]> tokensData = datasetPreprocessor.getTokensData(encoded);
        double[][] outputVectors = vectorizeService.generateVectors(tokensData.getLast());
        outputVectors = dropout.applyDropoutMaskAndScale(outputVectors, dropout.generateDropoutMask(outputVectors.length));
        for (TransformerBlock transformer : transformers) {
            outputVectors = transformer.forward(outputVectors);
        }
        outputVectors = layerNormalizer.normalize(outputVectors);
        outputVectors = processVectorsByLinearLayer(finalLayer, outputVectors);
        return outputVectors;
    }

    public double[][] processVectorsByLinearLayer(LinearLayer layer, double[][] vectors) {
        double[][] output = new double[vectors.length][];
        for (int i = 0; i < vectors.length; i++) {
            output[i] = layer.propagationSignal(vectors[i]);
        }
        return output;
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

        public GptModel build() {
            Tokenizer tokenizer = new Tokenizer();
            DatasetPreprocessor datasetPreprocessor = new DatasetPreprocessor(inputVectorsCount, stride);
            VectorizeService vectorizeService = new VectorizeService(vocabularySize, modelDimension, inputVectorsCount);
            Dropout dropout = new Dropout(dropoutRate);
            LayerNormalizer layerNormalizer = new LayerNormalizer(inputVectorsCount);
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
            return new GptModel(
                    tokenizer,
                    datasetPreprocessor,
                    vectorizeService,
                    dropout,
                    transformerBlocks,
                    layerNormalizer,
                    finalLayer
            );
        }
    }

    public Tokenizer getTokenizer() {
        return tokenizer;
    }
}

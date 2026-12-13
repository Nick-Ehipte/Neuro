package com.ehipte.neuralnetwork.llm.core.tokenize;

import com.ehipte.neuralnetwork.llm.core.tokenize.model.TrainingExample;

import java.util.ArrayList;
import java.util.List;

/**
 * Класс осуществляющий подготовку тренировочных данных из последовательности токенов.
 */
public class DatasetPreprocessor {

    /**
     * Максимальная длина последовательности токенов
     */
    private final int maxLength;


    public DatasetPreprocessor(int maxLength) {
        if (maxLength <= 0) {
            throw new IllegalArgumentException("Длина последовательности токенов должна быть больше 0");
        }
        this.maxLength = maxLength;
    }


    /**
     * Преобразует последовательность токенов в тренировочные данные состоящие из входных и целевых данных.
     *
     * @param tokens входящая последовательность токенов
     * @return лист тренировочных данных
     */
    public List<TrainingExample> getTrainingData(List<Integer> tokens, int stride) {
        if (stride <= 0) {
            throw new IllegalArgumentException("Смещение должно быть больше 0");
        }
        List<TrainingExample> trainingData = new ArrayList<>();

        if (tokens.size() < 2) {
            return trainingData;
        }

        int sequenceLength = Math.min(maxLength, tokens.size() - 1);

        for (int i = 0; i + sequenceLength < tokens.size(); i += stride) {
            int[] input = new int[sequenceLength];
            int[] target = new int[sequenceLength];

            for (int j = 0; j < sequenceLength; j++) {
                input[j] = tokens.get(i + j);
                target[j] = tokens.get(i + j + 1);
            }

            trainingData.add(new TrainingExample(input, target));
        }

        return trainingData;
    }

    /**
     * Преобразует последовательность токенов в массив токенов
     *
     * @param inputTokens входящая последовательность токенов
     * @return массив токенов
     */
    public int[] getTokensData(List<Integer> inputTokens) {
        int[] tokensData = new int[inputTokens.size()];
        for (int i = 0; i < inputTokens.size(); i++) {
            tokensData[i] = inputTokens.get(i);
        }
        return tokensData;
    }
}

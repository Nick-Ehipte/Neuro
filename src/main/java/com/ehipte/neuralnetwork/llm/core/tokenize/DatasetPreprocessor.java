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

    /**
     * Смещение в выборке данных для реализации скользящего окна
     */
    private final int stride;

    public DatasetPreprocessor(int maxLength, int stride) {
        if (maxLength <= 0) {
            throw new IllegalArgumentException("Длина последовательности токенов должна быть больше 0");
        }
        if (stride <= 0) {
            throw new IllegalArgumentException("Смещение должно быть больше 0");
        }
        this.maxLength = maxLength;
        this.stride = stride;
    }


    /**
     * Преобразует последовательность токенов в тренировочные данные состоящие из входных и целевых данных.
     *
     * @param inputTokensSequence входящая последовательность токенов
     * @return лист тренировочных данных
     */
    public List<TrainingExample> getTrainingData(List<Integer> inputTokensSequence) {
        List<TrainingExample> trainingData = new ArrayList<>();

        List<int[]> inputsData = getTokensData(inputTokensSequence);
        //to do мы модифицируем исходную коллекцию!!! поменять если критично
        inputTokensSequence.removeFirst();
        List<int[]> targetData = getTokensData(inputTokensSequence);

        for (int i = 0; i < inputsData.size(); i++) {
            trainingData.add(new TrainingExample(inputsData.get(i), targetData.get(i)));
        }
        return trainingData;
    }

//    public List<TrainingExample> getTrainingData(List<Integer> tokens) {
//        List<TrainingExample> trainingData = new ArrayList<>();
//
//        if (tokens.size() < 2) {
//            return trainingData;
//        }
//
//        int sequenceLength = Math.min(maxLength, tokens.size() - 1);
//
//        for (int i = 0; i + sequenceLength < tokens.size(); i += stride) {
//            int[] input = new int[sequenceLength];
//            int[] target = new int[sequenceLength];
//
//            for (int j = 0; j < sequenceLength; j++) {
//                input[j] = tokens.get(i + j);
//                target[j] = tokens.get(i + j + 1);
//            }
//
//            trainingData.add(new TrainingExample(input, target));
//        }
//
//        return trainingData;
//    }

    /**
     * Преобразует последовательность токенов в массив последовательностей заданной длины.
     *
     * @param inputTokens входящая последовательность токенов
     * @return массив последовательностей заданной длины, возвращает лист с одной последовательностью токенов,
     * если количество токенов меньше максимальной длины
     */
    public List<int[]> getTokensData(List<Integer> inputTokens) {
        List<int[]> tokensData = new ArrayList<>();
        if (inputTokens.size() <= maxLength) {
            int[] input = new int[inputTokens.size()];
            for (int i = 0; i < inputTokens.size(); i++) {
                input[i] = inputTokens.get(i);
            }
            tokensData.add(input);
            return tokensData;
        }
        for (int i = 0; i < inputTokens.size(); i += stride) {
            int[] oneInput = new int[maxLength];
            if (i + maxLength <= inputTokens.size()) {
                for (int j = i, k = 0; j < i + maxLength && k < maxLength; j++, k++) {
                    oneInput[k] = (inputTokens.get(j));
                }
                tokensData.add(oneInput);
            }
        }
        return tokensData;
    }
}

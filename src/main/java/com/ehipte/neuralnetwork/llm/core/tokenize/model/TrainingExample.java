package com.ehipte.neuralnetwork.llm.core.tokenize.model;

public record TrainingExample(int[] inputTokens, int[] targetTokens) {
}

package com.ehipte.neuralnetwork.llm.core;

public record TopKLogits(double[] logits, int[] indexes) {
}

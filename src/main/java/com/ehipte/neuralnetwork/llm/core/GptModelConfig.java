package com.ehipte.neuralnetwork.llm.core;

import java.io.Serial;
import java.io.Serializable;

public record GptModelConfig(
        int vocabularySize,
        int inputVectorsCount,
        int modelDimension,
        int transformersBlockCount,
        int headsCount,
        int ffnExpansionFactor
) implements Serializable {

    @Serial
    private static final long serialVersionUID = 6L;
}

package com.ehipte.neuralnetwork.llm.core;

import java.io.Serial;
import java.io.Serializable;

public record TrainingModelConfig(
        double beta1,
        double beta2,
        double learningRate,
        double weightDecay,
        double dropoutRate
) implements Serializable {

    @Serial
    private static final long serialVersionUID = 7L;
}

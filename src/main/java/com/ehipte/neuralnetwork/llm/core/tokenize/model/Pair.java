package com.ehipte.neuralnetwork.llm.core.tokenize.model;

import java.io.Serial;
import java.io.Serializable;

public record Pair(String firstSequence, String secondSequence) implements Serializable {

    @Serial
    private static final long serialVersionUID = 8L;
}

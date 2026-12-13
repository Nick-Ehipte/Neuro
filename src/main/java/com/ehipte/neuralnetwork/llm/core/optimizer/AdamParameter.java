package com.ehipte.neuralnetwork.llm.core.optimizer;

import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;

import java.io.Serial;
import java.io.Serializable;

public record AdamParameter<V>(Parameter<V> parameter, V v, V m) implements Serializable {
    @Serial
    private static final long serialVersionUID = 4L;
}

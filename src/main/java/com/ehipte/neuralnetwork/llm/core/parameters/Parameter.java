package com.ehipte.neuralnetwork.llm.core.parameters;

import lombok.Getter;

import java.io.Serial;
import java.io.Serializable;

@Getter
public abstract class Parameter<V> implements Serializable {

    @Serial
    private static final long serialVersionUID = 1L;

    private final V values;
    private final V gradients;

    public Parameter(V values, V gradients) {
        this.values = values;
        this.gradients = gradients;
    }

    public abstract ParameterType getParameterType();

}

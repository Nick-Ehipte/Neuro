package com.ehipte.neuralnetwork.llm.core.parameters;

public abstract class Parameter<V> {

    private final V values;
    private final V gradients;

    public Parameter(V values, V gradients) {
        this.values = values;
        this.gradients = gradients;
    }

    public abstract ParameterType getParameterType();

    public V getValues() {
        return values;
    }

    public V getGradients() {
        return gradients;
    }
}

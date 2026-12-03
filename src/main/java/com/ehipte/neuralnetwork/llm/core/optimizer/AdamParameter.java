package com.ehipte.neuralnetwork.llm.core.optimizer;

import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;

public class AdamParameter<V> {

    private final Parameter<V> parameter;
    private final V v;
    private final V m;

    public AdamParameter(Parameter<V> parameter, V v, V m) {
        this.parameter = parameter;
        this.v = v;
        this.m = m;
    }


    public Parameter<V> getParameter() {
        return parameter;
    }

    public V getV() {
        return v;
    }

    public V getM() {
        return m;
    }
}

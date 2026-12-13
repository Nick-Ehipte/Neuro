package com.ehipte.neuralnetwork.llm.core;

import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;

import java.util.List;

public interface Trainable {
    List<Parameter<?>> getParameters();
    void clearGradients();
}

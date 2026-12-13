package com.ehipte.neuralnetwork.llm.core.parameters;

import java.io.Serial;
import java.io.Serializable;

public class VectorParameter extends Parameter<double[]> implements Serializable {

    @Serial
    private static final long serialVersionUID = 3L;

    private final int vectorSize;

    public VectorParameter(double[] values, double[] gradients) {
        super(values, gradients);
        this.vectorSize = values.length;
    }

    public int getVectorSize() {
        return vectorSize;
    }

    @Override
    public ParameterType getParameterType() {
        return ParameterType.VECTOR;
    }
}

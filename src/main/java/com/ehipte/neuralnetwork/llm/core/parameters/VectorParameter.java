package com.ehipte.neuralnetwork.llm.core.parameters;

public class VectorParameter extends Parameter<double[]> {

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

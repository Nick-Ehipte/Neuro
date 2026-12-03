package com.ehipte.neuralnetwork.llm.core.parameters;

public class MatrixParameter extends Parameter<double[][]> {

    private final int firstMatrixSize;
    private final int secondMatrixSize;

    public MatrixParameter(double[][] values, double[][] gradients) {
        super(values, gradients);
        this.firstMatrixSize = values.length;
        this.secondMatrixSize = values[0].length;
    }

    public int getFirstMatrixSize() {
        return firstMatrixSize;
    }

    public int getSecondMatrixSize() {
        return secondMatrixSize;
    }

    @Override
    public ParameterType getParameterType() {
        return ParameterType.MATRIX;
    }
}

package com.ehipte.neuralnetwork.llm.core.parameters;

import java.io.Serial;
import java.io.Serializable;

public class MatrixParameter extends Parameter<double[][]> implements Serializable {

    @Serial
    private static final long serialVersionUID = 2L;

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

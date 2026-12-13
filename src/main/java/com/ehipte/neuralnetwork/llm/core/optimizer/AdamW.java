package com.ehipte.neuralnetwork.llm.core.optimizer;

import com.ehipte.neuralnetwork.llm.core.parameters.MatrixParameter;
import com.ehipte.neuralnetwork.llm.core.parameters.Parameter;
import com.ehipte.neuralnetwork.llm.core.parameters.ParameterType;
import com.ehipte.neuralnetwork.llm.core.parameters.VectorParameter;

import java.util.ArrayList;
import java.util.List;

public class AdamW {

    private static final double EPSILON = 1e-8;

    private final List<AdamParameter<?>> adamParameters;
    private long step;
    private final double beta1;
    private final double beta2;
    private double learningRate;
    private final double weightDecay;

    public static AdamW.Builder builder() {
        return new AdamW.Builder();
    }

    public AdamW(
            List<AdamParameter<?>> adamParameters,
            double beta1,
            double beta2,
            double learningRate,
            double weightDecay,
            long step
    ) {
        this.adamParameters = adamParameters;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.learningRate = learningRate;
        this.weightDecay = weightDecay;
        this.step = step;
    }

    public void step(int batchSize) {
        for (AdamParameter<?> adamParameter : adamParameters) {
            if (adamParameter.parameter().getParameterType().equals(ParameterType.MATRIX)) {
                double[][] weights = (double[][]) adamParameter.parameter().getValues();
                double[][] gradients = (double[][]) adamParameter.parameter().getGradients();
                double[][] matrixM = (double[][]) adamParameter.m();
                double[][] matrixV = (double[][]) adamParameter.v();
                for (int i = 0; i < weights.length; i++) {
                    for (int j = 0; j < weights[i].length; j++) {
                        double newM = calculateM(matrixM[i][j], gradients[i][j] / batchSize);
                        double newV = calculateV(matrixV[i][j], gradients[i][j] / batchSize);
                        matrixM[i][j] = newM;
                        matrixV[i][j] = newV;
                        newM = applyBiasCorrection(newM, beta1);
                        newV = applyBiasCorrection(newV, beta2);
                        double update = newM / (Math.sqrt(newV) + EPSILON);
                        weights[i][j] = weights[i][j] - learningRate * update - learningRate * weightDecay * weights[i][j];
                    }
                }
            } else if (adamParameter.parameter().getParameterType().equals(ParameterType.VECTOR)) {
                double[] weights = (double[]) adamParameter.parameter().getValues();
                double[] gradients = (double[]) adamParameter.parameter().getGradients();
                double[] matrixM = (double[]) adamParameter.m();
                double[] matrixV = (double[]) adamParameter.v();
                for (int i = 0; i < weights.length; i++) {
                    double newM = calculateM(matrixM[i], gradients[i] / batchSize);
                    double newV = calculateV(matrixV[i], gradients[i] / batchSize);
                    matrixM[i] = newM;
                    matrixV[i] = newV;
                    newM = applyBiasCorrection(newM, beta1);
                    newV = applyBiasCorrection(newV, beta2);
                    double update = newM / (Math.sqrt(newV) + EPSILON);
                    weights[i] = weights[i] - learningRate * update - learningRate * weightDecay * weights[i];
                }
            }
        }
        step++;
    }


    private double calculateM(double prevM, double error) {
        return prevM * beta1 + (1 - beta1) * error;
    }

    private double calculateV(double prevV, double error) {
        return prevV * beta2 + (1 - beta2) * Math.pow(error, 2);
    }

    private double applyBiasCorrection(double param, double beta) {
        return param / (1 - Math.pow(beta, step));
    }


    public static class Builder {

        private List<Parameter<?>> parameters;
        private double beta1 = 0.9;
        private double beta2 = 0.95;
        private double learningRate = 3e-4;
        private double weightDecay = 0.1;
        private long step = 1;

        public Builder beta1(double beta1) {
            if (beta1 < 0 || beta1 >= 1) {
                throw new IllegalArgumentException("Коэффициент beta2 должен в диапазоне 0 <= beta1 < 1");
            }
            this.beta1 = beta1;
            return this;
        }

        public Builder beta2(double beta2) {
            if (beta2 < 0 || beta2 >= 1) {
                throw new IllegalArgumentException("Коэффициент beta2 должен в диапазоне 0 <= beta2 < 1");
            }
            this.beta2 = beta2;
            return this;
        }

        public Builder learningRate(double learningRate) {
            if (learningRate <= 0) {
                throw new IllegalArgumentException("Коэффициент обучения должен быть больше 0");
            }
            this.learningRate = learningRate;
            return this;
        }

        public Builder weightDecay(double weightDecay) {
            if (weightDecay < 0) {
                throw new IllegalArgumentException("Коэффициент регуляризации затухания весов не может быть меньше 0");
            }
            this.weightDecay = weightDecay;
            return this;
        }

        public Builder step(long step) {
            if (step <= 0) {
                throw new IllegalArgumentException("Шаг оптимизатора не может быть меньше 1");
            }
            this.step = step;
            return this;
        }

        public Builder parameters(List<Parameter<?>> parameters) {
            if (parameters.isEmpty()) {
                throw new IllegalArgumentException("Список параметров не должен быть пустым");
            }
            this.parameters = parameters;
            return this;
        }

        private List<AdamParameter<?>> initializeAdamParameters(List<Parameter<?>> parameters) {
            List<AdamParameter<?>> adamParameters = new ArrayList<>();
            for (Parameter<?> parameter : parameters) {
                if (parameter.getParameterType().equals(ParameterType.MATRIX)) {
                    int firstMatrixSize = ((MatrixParameter) parameter).getFirstMatrixSize();
                    int secondMatrixSize = ((MatrixParameter) parameter).getSecondMatrixSize();
                    AdamParameter<double[][]> adamParameter = new AdamParameter<>(
                            ((MatrixParameter) parameter),
                            new double[firstMatrixSize][secondMatrixSize],
                            new double[firstMatrixSize][secondMatrixSize]
                    );
                    adamParameters.add(adamParameter);
                } else if (parameter.getParameterType().equals(ParameterType.VECTOR)) {
                    int vectorSize = ((VectorParameter) parameter).getVectorSize();
                    AdamParameter<double[]> adamParameter = new AdamParameter<>(
                            ((VectorParameter) parameter),
                            new double[vectorSize],
                            new double[vectorSize]
                    );
                    adamParameters.add(adamParameter);
                }
            }
            return adamParameters;
        }

        public AdamW build() {
            if (parameters == null) {
                throw new IllegalStateException("Список параметров должен быть проинициализирован ");
            }
            return new AdamW(
                    initializeAdamParameters(parameters),
                    beta1,
                    beta2,
                    learningRate,
                    weightDecay,
                    step
            );
        }
    }

    public List<AdamParameter<?>> getAdamParameters() {
        return adamParameters;
    }

    public long getStep() {
        return step;
    }
}

package com.ehipte.neuralnetwork.llm.utils;

public class Matrix {

    public static double[][] transpose(double[][] matrix) {
        double[][] transposedMatrix = new double[matrix[0].length][matrix.length];
        for (int i = 0; i < matrix.length; i++) {
            for (int j = 0; j < matrix[i].length; j++) {
                transposedMatrix[j][i] = matrix[i][j];
            }
        }
        return transposedMatrix;
    }

    public static double[][] multiply(double[][] firstMatrix, double[][] secondMatrix) {
        if (firstMatrix[0].length != secondMatrix.length) {
            throw new IllegalArgumentException("Количество столбцов первой матрицы должно совпадать с количеством строк второй матрицы.");
        }
        double[][] multipliedMatrix = new double[firstMatrix.length][secondMatrix[0].length];
        for (int i = 0; i < firstMatrix.length; i++) {
            for (int k = 0; k < secondMatrix.length; k++) {
                double element = firstMatrix[i][k];
                for (int j = 0; j < secondMatrix[0].length; j++) {
                    multipliedMatrix[i][j] += element * secondMatrix[k][j];
                }
            }
        }
        return multipliedMatrix;
    }
}

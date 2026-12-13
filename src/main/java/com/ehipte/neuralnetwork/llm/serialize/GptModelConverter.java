package com.ehipte.neuralnetwork.llm.serialize;

import com.ehipte.neuralnetwork.llm.core.GptModel;
import com.ehipte.neuralnetwork.llm.core.GptModelConfig;
import com.ehipte.neuralnetwork.llm.core.TrainingModelConfig;
import com.ehipte.neuralnetwork.llm.core.optimizer.AdamParameter;
import com.ehipte.neuralnetwork.llm.core.parameters.MatrixParameter;
import com.ehipte.neuralnetwork.llm.core.parameters.ParameterType;
import com.ehipte.neuralnetwork.llm.core.parameters.VectorParameter;
import com.ehipte.neuralnetwork.llm.core.tokenize.Tokenizer;

import java.util.List;

public class GptModelConverter {

    public GptModelDto toDto(GptModel model) {
        GptModelConfig modelConfig = model.getGptModelConfig();
        TrainingModelConfig trainingConfig = model.getTrainingModelConfig();
        return new GptModelDto(
                modelConfig,
                trainingConfig,
                model.getAdamW().getAdamParameters(),
                model.getTokenizer().getVocabulary(),
                model.getTokenizer().getMergeRanks(),
                model.getAdamW().getStep()
        );
    }

    public GptModel toModel(GptModelDto dto) {
        GptModelConfig modelConfig = dto.getGptModelConfig();
        TrainingModelConfig trainingConfig = dto.getTrainingModelConfig();
        Tokenizer tokenizer = new Tokenizer(dto.getVocabulary(), dto.getMergeRanks());
        GptModel model = GptModel.builder()
                .vocabularySize(modelConfig.vocabularySize())
                .inputVectorsCount(modelConfig.inputVectorsCount())
                .modelDimension(modelConfig.modelDimension())
                .transformersBlockCount(modelConfig.transformersBlockCount())
                .headsCount(modelConfig.headsCount())
                .ffnExpansionFactor(modelConfig.ffnExpansionFactor())
                .beta1(trainingConfig.beta1())
                .beta2(trainingConfig.beta2())
                .learningRate(trainingConfig.learningRate())
                .weightDecay(trainingConfig.weightDecay())
                .dropoutRate(trainingConfig.dropoutRate())
                .step(dto.getOptimizerStep())
                .tokenizer(tokenizer)
                .build();

        List<AdamParameter<?>> adamParameters = model.getAdamW().getAdamParameters();
        List<AdamParameter<?>> dtoAdamParameters = dto.getAdamParameters();
        if (adamParameters.size() != dtoAdamParameters.size()) {
            throw new IllegalStateException("Несовпадение размеров параметров загружаемой модели");
        }

        for (int i = 0; i < adamParameters.size(); i++) {
            AdamParameter<?> adamParameter = adamParameters.get(i);
            AdamParameter<?> dtoAdamParameter = dtoAdamParameters.get(i);
            if (adamParameter.parameter().getParameterType().equals(ParameterType.MATRIX)) {
                MatrixParameter parameter = (MatrixParameter) adamParameter.parameter();
                MatrixParameter dtoParameter = (MatrixParameter) dtoAdamParameter.parameter();
                double[][] values = parameter.getValues();
                double[][] dtoValues = dtoParameter.getValues();
                double[][] m = (double[][]) adamParameter.m();
                double[][] dtoM = (double[][]) dtoAdamParameter.m();
                double[][] v = (double[][]) adamParameter.v();
                double[][] dtoV = (double[][]) dtoAdamParameter.v();
                for (int j = 0; j < values.length; j++) {
                    values[j] = dtoValues[j];
                }
                System.arraycopy(dtoM, 0, m, 0, m.length);
                System.arraycopy(dtoV, 0, v, 0, v.length);
            } else {
                VectorParameter parameter = (VectorParameter) adamParameter.parameter();
                VectorParameter dtoParameter = (VectorParameter) dtoAdamParameter.parameter();
                double[] values = parameter.getValues();
                double[] dtoValues = dtoParameter.getValues();
                double[] m = (double[]) adamParameter.m();
                double[] dtoM = (double[]) dtoAdamParameter.m();
                double[] v = (double[]) adamParameter.v();
                double[] dtoV = (double[]) dtoAdamParameter.v();
                for (int j = 0; j < values.length; j++) {
                    values[j] = dtoValues[j];
                }
                System.arraycopy(dtoM, 0, m, 0, m.length);
                System.arraycopy(dtoV, 0, v, 0, v.length);
            }
        }
        return model;
    }
}

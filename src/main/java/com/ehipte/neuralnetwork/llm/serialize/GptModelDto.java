package com.ehipte.neuralnetwork.llm.serialize;

import com.ehipte.neuralnetwork.llm.core.GptModelConfig;
import com.ehipte.neuralnetwork.llm.core.TrainingModelConfig;
import com.ehipte.neuralnetwork.llm.core.optimizer.AdamParameter;
import com.ehipte.neuralnetwork.llm.core.tokenize.model.Pair;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

import java.io.Serial;
import java.io.Serializable;
import java.util.List;
import java.util.Map;

@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
public class GptModelDto implements Serializable {

    @Serial
    private static final long serialVersionUID = 5L;

    private GptModelConfig gptModelConfig;
    private TrainingModelConfig trainingModelConfig;
    private List<AdamParameter<?>> adamParameters;
    private Map<String, Integer> vocabulary;
    private Map<Integer, Pair> mergeRanks;
    private long optimizerStep;
}

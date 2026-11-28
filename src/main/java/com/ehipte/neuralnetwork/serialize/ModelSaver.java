package com.ehipte.neuralnetwork.serialize;

import com.ehipte.neuralnetwork.core.GptModel;
import tools.jackson.databind.ObjectMapper;

import java.nio.file.Path;

public class ModelSaver {

    private final ObjectMapper objectMapper;

    public ModelSaver() {
        this.objectMapper = new ObjectMapper();
    }

    public void saveModel(GptModel model, String filePath) {
        Path path = Path.of(filePath);
        objectMapper.writeValue(path, model);
    }

    public GptModel deserialize(String filePath) {
        Path path = Path.of(filePath);
        return objectMapper.readValue(path, GptModel.class);
    }
}

package com.ehipte.neuralnetwork.llm.serialize;

import com.ehipte.neuralnetwork.llm.core.GptModel;
import lombok.extern.slf4j.Slf4j;

import java.io.*;

@Slf4j
public class ModelSaver {

    private final GptModelConverter gptModelConverter;

    public ModelSaver(GptModelConverter gptModelConverter) {
        this.gptModelConverter = gptModelConverter;
    }

    public void save(GptModel model, String filePath) {
        GptModelDto dto = gptModelConverter.toDto(model);
        try (ObjectOutputStream out =
                     new ObjectOutputStream(new FileOutputStream(filePath))) {
            out.writeObject(dto);
        } catch (IOException e) {
            log.error("Ошибка при попытке сохранения модели", e);
            throw new RuntimeException("Ошибка при попытке сохранения модели", e);
        }
    }

    public GptModel load(String filePath) {
        try (ObjectInputStream in =
                     new ObjectInputStream(new FileInputStream(filePath))) {
            GptModelDto gptModelDto = (GptModelDto) in.readObject();
            return gptModelConverter.toModel(gptModelDto);
        } catch (Exception e) {
            log.error("Ошибка при попытке загрузки модели из файла", e);
            throw new RuntimeException("Ошибка при попытке загрузки модели из файла", e);
        }
    }
}

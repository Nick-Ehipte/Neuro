package com.ehipte.neuralnetwork.llm.utils;

import lombok.extern.slf4j.Slf4j;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.stream.Stream;

@Slf4j
public class DataLoader {

    public String loadTextFile(Path filePath) {
        StringBuilder stringBuilder = new StringBuilder();
        try (BufferedReader reader = Files.newBufferedReader(filePath)) {
            String line;
            while ((line = reader.readLine()) != null) {
                stringBuilder.append(line);
            }
        } catch (Exception e) {
            log.error("Проблема при загрузке текстового файла", e);
        }
        return stringBuilder.toString();
    }

    public String createCorpusFromFiles(String directoryPath) {
        StringBuilder corpus = new StringBuilder();
        Path directory = Paths.get(directoryPath);
        try (Stream<Path> walk = Files.walk(directory)) {
            List<Path> filesPath = walk.filter(Files::isRegularFile)
                    .filter(path -> path.toString().endsWith(".txt"))
                    .toList();
            for (Path path : filesPath) {
                corpus.append(loadTextFile(path));
            }
        } catch (IOException e) {
            log.error("Проблема при формировании корпуса данных", e);
        }
        return corpus.toString();
    }
}

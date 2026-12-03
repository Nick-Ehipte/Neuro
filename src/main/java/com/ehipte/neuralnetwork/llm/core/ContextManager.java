package com.ehipte.neuralnetwork.llm.core;

import java.util.List;

public class ContextManager {

    private final int maxLength;

    public ContextManager(int maxLength) {
        this.maxLength = maxLength;
    }

    public List<Integer> processContext(List<Integer> context) {
        while (context.size() > maxLength) {
            context.removeFirst();
        }
        return context;
    }
}

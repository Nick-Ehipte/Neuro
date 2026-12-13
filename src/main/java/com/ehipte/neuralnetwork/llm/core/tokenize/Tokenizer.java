package com.ehipte.neuralnetwork.llm.core.tokenize;

import com.ehipte.neuralnetwork.llm.core.tokenize.model.Pair;
import com.ehipte.neuralnetwork.llm.core.tokenize.model.PairToUpdate;
import lombok.Getter;

import java.util.*;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/**
 * Класс осуществляющий токенизацию входящего текста.
 */
@Getter
public class Tokenizer {

    private static final Pattern PATTERN = Pattern.compile("[\\p{L}\\p{N}]+|\\s+|[^\\p{L}\\p{N}\\s]", Pattern.UNICODE_CHARACTER_CLASS);

    /**
     * Словарь токенов. Последовательность символов/символ/слово:идентификатор токена
     */
    private final Map<String, Integer> vocabulary;

    /**
     * Словарь токенов. Идентификатор токена:Последовательность символов/символ/слово
     */
    private final Map<Integer, String> reverseVocabulary;

    /**
     * Ранги слияний
     */
    private final Map<Integer, Pair> mergeRanks;

    private final int vocabularySize;

    public Tokenizer(int vocabularySize) {
        this.vocabularySize = vocabularySize;
        this.vocabulary = new HashMap<>();
        this.reverseVocabulary = new HashMap<>();
        this.mergeRanks = new TreeMap<>();
    }

    public Tokenizer(
            Map<String, Integer> vocabulary,
            Map<Integer, Pair> mergeRanks
    ) {
        this.vocabulary = vocabulary;
        this.mergeRanks = mergeRanks;
        this.vocabularySize = vocabulary.size();
        this.reverseVocabulary = new TreeMap<>();
        populateReverseVocabulary();
    }

    /**
     * Тренировка токенизатора, инициализация и заполнение словаря до необходимых значений
     *
     * @param text тренировочный текст
     */
    public void train(String text) {
        List<String> split = splitTextToWords(text);
        //Слова в тексте:частота встречаемости в тексте
        Map<String, Long> wordToFrequency = calculateFrequency(split);

        Map<List<String>, Long> uniqueWordsInSymbols = splitWordsToSymbols(wordToFrequency);
        for (Map.Entry<List<String>, Long> listLongEntry : uniqueWordsInSymbols.entrySet()) {
            initializeVocabulary(listLongEntry.getKey());
        }
        bpeProcessing(vocabularySize, uniqueWordsInSymbols);
        populateReverseVocabulary();
    }

    /**
     * Разбивает входящий текст на токены и кодирует их
     *
     * @param inputText входной текст
     * @return последовательность токенов
     */
    public List<Integer> encode(String inputText) {
        List<Integer> tokenizedText = new ArrayList<>();

        List<String> textToSymbols = splitTextToSymbols(inputText);

        Set<Pair> collectedPairs;

        boolean hasPairToUpdate = true;

        while (hasPairToUpdate) {
            collectedPairs = collectPairs(textToSymbols);
            hasPairToUpdate = updateTextWithPair(collectedPairs, textToSymbols);
        }

        for (String textToSymbol : textToSymbols) {
            tokenizedText.add(vocabulary.get(textToSymbol));
        }
        return tokenizedText;
    }

    /**
     * Преобразует последовательность токенов в текст
     *
     * @param tokens входящая последовательность токенов
     * @return преобразует токены в текст и возвращает строку
     */
    public String decode(List<Integer> tokens) {
        StringBuilder builder = new StringBuilder();
        for (Integer token : tokens) {
            for (Map.Entry<String, Integer> entry : vocabulary.entrySet()) {
                if (entry.getValue().equals(token)) {
                    builder.append(entry.getKey());
                }
            }
        }
        return builder.toString();
    }

    /**
     * Обновляем текст согласно заданным парам. Обновляем пары согласно рангам слияний.
     *
     * @param collectedPairs пары из которых состоит текст
     * @param textToSymbols  текст для обновления
     * @return true если была произведена замена отдельных символов/последовательностей символов
     * на одну последовательность символов. Возвращает false больше нет известных возможных слияний.
     */
    private boolean updateTextWithPair(Set<Pair> collectedPairs, List<String> textToSymbols) {
        for (Map.Entry<Integer, Pair> pairEntry : mergeRanks.entrySet()) {
            Pair pair = pairEntry.getValue();
            if (collectedPairs.contains(pair)) {

                ListIterator<String> iter = textToSymbols.listIterator();
                while (iter.hasNext()) {
                    String current = iter.next();

                    if (current.equals(pair.firstSequence()) && iter.hasNext()) {
                        String next = iter.next();

                        if (next.equals(pair.secondSequence())) {
                            iter.remove();
                            iter.previous();
                            iter.set(pair.firstSequence() + pair.secondSequence());
                        } else {
                            iter.previous();
                        }
                    }
                }
                return true;
            }
        }
        return false;
    }

    /**
     * Собирает все уникальные последовательности/пары символов в тексте
     *
     * @param textToSymbols текст разбитый изначально на символы, а в последствии преобразованный в последовательности/пары символов
     * @return возвращает множество пар
     */
    //получаем все уникальные пары символов/последовательностей символов
    private Set<Pair> collectPairs(List<String> textToSymbols) {
        Set<Pair> pairs = new HashSet<>();
        for (int i = 0; i < textToSymbols.size() - 1; i++) {
            Pair pair = new Pair(textToSymbols.get(i), textToSymbols.get(i + 1));
            pairs.add(pair);
        }
        return pairs;
    }

    /**
     * Разбиваем исходный текст на слова, знаки препинания и пробелы
     *
     * @param inputText входящий текст
     * @return лист слов, знаков препинания и пробелов
     */
    public List<String> splitTextToWords(String inputText) {
        List<String> split = new ArrayList<>();
        Matcher matcher = PATTERN.matcher(inputText);
        while (matcher.find()) {
            split.add(matcher.group());
        }
        return split;
    }

    /**
     * Разбиваем исходный текст на символы
     *
     * @param inputText входящий текст
     * @return возвращает весь текст как лист символов
     * (используются строки для того, чтобы впоследствии менять символы на пары и последовательности)
     */
    public List<String> splitTextToSymbols(String inputText) {
        return Arrays.stream(inputText.split("")).collect(Collectors.toList());
    }

    /**
     * Разбиваем пары слово:частота встречаемости на массив символов:частота встречаемости
     *
     * @param words словарь слов и их частота встречаемости в тексте
     * @return словарь слов в виде массива символов и их частота встречаемости в тексте
     * (используются строки для того, чтобы впоследствии менять символы на пары и последовательности)
     */
    public Map<List<String>, Long> splitWordsToSymbols(Map<String, Long> words) {
        Map<List<String>, Long> wordsInSymbols = new HashMap<>();
        for (Map.Entry<String, Long> entry : words.entrySet()) {
            char[] symbols = entry.getKey().toCharArray();
            List<String> symbolsInString = new ArrayList<>();
            for (char symbol : symbols) {
                symbolsInString.add(String.valueOf(symbol));
            }
            wordsInSymbols.put(symbolsInString, entry.getValue());
        }
        return wordsInSymbols;
    }

    /**
     * Подсчитываем встречаемость слова в тексте и формируем словарь слово:частота встречаемости в тексте
     *
     * @param text исходный текст разбитый на слова, знаки препинания и пробелы
     * @return словарь слов/знак препинания/пробел: частота встречаемости в тексте
     */
    public Map<String, Long> calculateFrequency(List<String> text) {
        return text.parallelStream()
                .collect(Collectors.groupingByConcurrent(
                        Function.identity(),
                        Collectors.counting()
                ));
    }

    /**
     * Вычисляем наиболее популярные пары и добавляем их в словарь и ранги слияний
     *
     * @param vocabularySize величина до которой будет производиться наполнение словаря
     */
    public void bpeProcessing(int vocabularySize, Map<List<String>, Long> uniqueWordsInSymbols) {
        while (vocabulary.size() < vocabularySize) {
            Map<PairToUpdate, Long> pairsFrequency = new HashMap<>();

            for (Map.Entry<List<String>, Long> entries : uniqueWordsInSymbols.entrySet()) {

                List<String> wordInSymbolSequence = entries.getKey();

                for (int i = 0; i < wordInSymbolSequence.size() - 1; i++) {

                    String sequence = wordInSymbolSequence.get(i) + wordInSymbolSequence.get(i + 1);
                    PairToUpdate pairToUpdate = new PairToUpdate(
                            sequence,
                            wordInSymbolSequence.get(i),
                            wordInSymbolSequence.get(i + 1)
                    );
                    if (pairsFrequency.containsKey(pairToUpdate)) {
                        Long newFrequency = pairsFrequency.get(pairToUpdate) + entries.getValue();
                        pairsFrequency.put(pairToUpdate, newFrequency);
                    } else {
                        pairsFrequency.put(pairToUpdate, entries.getValue());
                    }
                }
            }

            Optional<Map.Entry<PairToUpdate, Long>> opt = pairsFrequency.entrySet().stream().max(Map.Entry.comparingByValue());
            if (opt.isPresent()) {
                PairToUpdate pair = opt.get().getKey();
                populateVocabulary(pair.sequence());
                mergeRanks.putIfAbsent(mergeRanks.size(), new Pair(pair.firstSymbols(), pair.secondSymbols()));
                replaceCharsToCharSequenceInMap(pair.sequence(), pair.firstSymbols(), pair.secondSymbols(), uniqueWordsInSymbols);
            }
        }
    }

    /**
     * Заменяем отдельные символы/последовательности символов на одну последовательность символов в uniqueWordsInSymbols
     *
     * @param pair           новая последовательность
     * @param firstSequence  первый символ/последовательность
     * @param secondSequence второй символ/последовательность
     */
    public void replaceCharsToCharSequenceInMap(String pair, String firstSequence, String secondSequence, Map<List<String>, Long> uniqueWordsInSymbols) {
        for (Map.Entry<List<String>, Long> listIntegerEntry : uniqueWordsInSymbols.entrySet()) {
            List<String> currentWord = listIntegerEntry.getKey();
            if (currentWord.size() < 2) {
                continue;
            }
            if (!currentWord.contains(firstSequence) || !currentWord.contains(secondSequence)) {
                continue;
            }
            ListIterator<String> iter = currentWord.listIterator();

            while (iter.hasNext()) {
                String current = iter.next();

                if (current.equals(firstSequence) && iter.hasNext()) {
                    String next = iter.next();

                    if (next.equals(secondSequence)) {
                        iter.remove();
                        iter.previous();
                        iter.set(pair);
                    } else {
                        iter.previous();
                    }
                }
            }
        }
    }

    /**
     * Инициализируем словарь символами
     *
     * @param characters исходный текст разбитый посимвольно
     */
    public void initializeVocabulary(List<String> characters) {
        //добавить спецсимвол <|endoftext|>
        for (String chars : characters) {
            vocabulary.putIfAbsent(chars, vocabulary.size());
        }
    }

    /**
     * Добавляем последовательность в словарь
     *
     * @param wordToPopulate добавляет последовательность символов в словарь
     */
    public void populateVocabulary(String wordToPopulate) {
        vocabulary.putIfAbsent(wordToPopulate, vocabulary.size());
    }

    /**
     * Заполняем реверсивный словарь токенов
     */
    public void populateReverseVocabulary() {
        for (Map.Entry<String, Integer> entry : vocabulary.entrySet()) {
            reverseVocabulary.putIfAbsent(entry.getValue(), entry.getKey());
        }
    }
}

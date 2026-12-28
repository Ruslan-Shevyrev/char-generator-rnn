import numpy as np
from tensorflow.keras.layers import Dense, SimpleRNN, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.text import Tokenizer
import pickle
import matplotlib.pyplot as plt
import requests
import re

import settings


def get_model(address, type_input=settings.TRAINING_SOURCE_TYPE, debug=settings.DEBUG):
    if type_input == 'http':
        response = requests.get(
            address,
            headers={'User-Agent': 'char-generator-rnn/1.0 (https://github.com/Ruslan-Shevyrev/char-generator-rnn)'},
            timeout=30,
        )
        response.raise_for_status()
        text = response.text
    elif type_input == 'file':
        with open(address, 'r', encoding='utf-8') as f:
            text = f.read()
            text = text.replace('\ufeff', '')  # убираем первый невидимый символ
    else:
        return

    text = re.sub(r'[^А-я ]', ' ', text)  # заменяем все символы кроме кириллицы на пустые символы
    text = re.sub(r'\s+', ' ', text)  # заменяем множественные пробелы на один
    text = text.strip()
    if len(text) <= settings.CONTEXT_LENGTH:
        raise ValueError(
            f'Training source {address!r} has {len(text)} usable characters. '
            f'At least {settings.CONTEXT_LENGTH + 1} are required.'
        )

    if debug is True:
        print(text)

    # парсим текст, как последовательность символов
    tokenizer = Tokenizer(num_words=settings.NUM_CHARACTERS, char_level=True)  # токенизируем на уровне символов
    tokenizer.fit_on_texts([text])  # формируем токены на основе частотности в нашем тексте

    if debug is True:
        print(tokenizer.word_index)

    with open(settings.TOKENIZER_PATH, 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    data = tokenizer.texts_to_matrix(text)  # преобразуем исходный текст в массив OHE
    n = data.shape[0] - settings.CONTEXT_LENGTH

    x = np.array([data[i:i + settings.CONTEXT_LENGTH, :] for i in range(n)])
    y = data[settings.CONTEXT_LENGTH:]  # предсказание следующего символа

    # print(data.shape)

    model = Sequential()
    model.add(Input((settings.CONTEXT_LENGTH, settings.NUM_CHARACTERS)))

    model.add(SimpleRNN(settings.RNN_UNITS, activation='tanh'))
    model.add(Dense(settings.NUM_CHARACTERS, activation='softmax'))
    model.summary()

    model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer='adam')

    history = model.fit(x, y, batch_size=settings.BATCH_SIZE, epochs=settings.EPOCHS)

    if debug is True:
        print(history.history.keys())
        plt.plot(history.history['accuracy'])
        plt.legend()
        plt.show()

    return tokenizer, model


def build_phrase(inp_str, tokenizer, model):
    for i in range(settings.GENERATED_CHARACTERS):
        x = []
        for j in range(i, i + settings.CONTEXT_LENGTH):
            x.append(tokenizer.texts_to_matrix(inp_str[j]))  # преобразуем символы в One-Hot-encoding

        x = np.array(x)
        inp = x.reshape(1, settings.CONTEXT_LENGTH, settings.NUM_CHARACTERS)

        pred = model.predict(inp)  # предсказываем OHE четвертого символа
        d = tokenizer.index_word[pred.argmax(axis=1)[0]]  # получаем ответ в символьном представлении

        inp_str += d  # дописываем строку

    return inp_str

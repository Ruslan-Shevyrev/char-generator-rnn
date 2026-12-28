# Посимвольный генератор текста на RNN

[Read in English](README.md)

Скрипт на Python обучает модель `SimpleRNN` в TensorFlow/Keras на русском тексте и дописывает начальную фразу по одному символу. По умолчанию он обучается на тексте из русской Википедии, использует шесть предыдущих символов как контекст и дописывает 50 символов к слову `Россия`.

## Запуск

```sh
python -m pip install tensorflow numpy matplotlib requests
python main.py
```

При каждом запуске скрипт обучает модель и выводит получившуюся фразу. Для загрузки текста из источника по умолчанию нужен интернет.

## Файлы проекта

- [main.py](main.py) запускает обучение и выводит сгенерированный текст.
- [nn.py](nn.py) загружает и подготавливает текст, обучает RNN и генерирует продолжение.
- [settings.py](settings.py) задаёт источник текста, начальную фразу, длину контекста и продолжения, а также параметры обучения. Для обучения на локальном файле в UTF-8 укажи `TRAINING_SOURCE_TYPE = 'file'` и запиши путь к файлу в `TRAINING_SOURCE`.

## Author

<a href="https://github.com/Ruslan-Shevyrev">
	<img src="https://github.com/Ruslan-Shevyrev/ruslan-shevyrev/blob/main/logo/ruslan-shevyrev-logo-signature-transparent.svg" width="260" alt="Ruslan Shevyrev on GitHub">
</a>

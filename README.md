# Character Generator RNN

[Читать на русском](README.ru.md)

A Python script that trains a TensorFlow/Keras `SimpleRNN` on Russian text and extends a seed phrase one character at a time. By default, it trains on text from Russian Wikipedia, uses the previous six characters as context, and appends 50 characters to `Россия`.

## Run

```sh
python -m pip install tensorflow numpy matplotlib requests
python main.py
```

The script trains the model each time it runs and prints the completed phrase. The default training source requires an internet connection.

## Project files

- [main.py](main.py) starts training and prints the generated text.
- [nn.py](nn.py) loads and prepares the text, trains the RNN, and generates the continuation.
- [settings.py](settings.py) defines the training source, seed phrase, context length, number of characters to generate, and training parameters. To train from a local UTF-8 file, set `TRAINING_SOURCE_TYPE = 'file'` and put the file path in `TRAINING_SOURCE`.

## Author

<a href="https://github.com/Ruslan-Shevyrev">
	<img src="https://github.com/Ruslan-Shevyrev/ruslan-shevyrev/blob/main/logo/ruslan-shevyrev-logo-signature-transparent.svg" width="260" alt="Ruslan Shevyrev on GitHub">
</a>

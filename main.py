import os

import settings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = settings.TF_LOG_LEVEL

import nn

tokenizer, model = nn.get_model(address=settings.TRAINING_SOURCE)
res = nn.build_phrase(settings.SEED_PHRASE, tokenizer, model)
print(res)

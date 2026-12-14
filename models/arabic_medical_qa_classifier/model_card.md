# Model card: Arabic medical question classifier

- **Task:** route an Arabic medical question to one of 5 categories: Musculoskeletal, Psychiatric disorders, Sexual health, Mental health, General medicine.
- **Model:** BiGRU (64 units, 64-dim embeddings, input 32 words, vocabulary 3000).
- **Data split:** 699 train / 150 validation / 150 test.
- **Test result:** accuracy 0.553, macro-F1 0.563.
- **Confidence rule:** below 0.5 the API answers uncertain (test set: 75% answered, 62.8% accurate on those).

## All models

| Model | Val macro-F1 | Test macro-F1 |
|---|---|---|
| TF-IDF chars + LogReg | 0.628 | 0.615 |
| Naive Bayes | 0.552 | 0.597 |
| TF-IDF words + LogReg | 0.545 | 0.593 |
| BiGRU | 0.512 | 0.563 |
| GRU | 0.437 | 0.384 |
| BiLSTM | 0.435 | 0.375 |
| SimpleRNN | 0.332 | 0.421 |
| LSTM | 0.314 | 0.371 |

## Limits

- Not a diagnostic tool and not medical advice; it only routes questions to a category.
- Trained on about 1000 questions from one website; many questions are cut at 30 words.
- Mental health and Psychiatric disorders overlap strongly and cause many of the errors.
- Only the first 32 words are used. Non-Arabic or unknown-word input is marked as not accepted.

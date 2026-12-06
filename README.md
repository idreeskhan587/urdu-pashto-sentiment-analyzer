# Urdu / Pashto Review Sentiment Analyzer

Classifies reviews written in **Urdu, Pashto, and Roman Urdu** as **positive, negative, or neutral**.

Skills used: NLP, TF-IDF (character n-grams), Naive Bayes, SVM, shallow neural network, XLM-RoBERTa (GPU), Gradio.

## Demo
Run `python app.py` and open the local link. Type a review and get the language and the sentiment.

<!-- Add a screenshot here: ![demo](demo.png) -->

## Data
I merged public datasets (not included in this repo, please download them yourself and check each license):

| Dataset | Language | Link |
|---|---|---|
| Roman Urdu Data Set (Sharf, 2017) | Roman Urdu | https://archive.ics.uci.edu/dataset/458 |
| Urdu tweet dataset with emoji scores (Batra et al., 2020) | Urdu | https://data.mendeley.com/datasets/rz3xg97rm5/1 |
| Urdu Sentiment Corpus v1 (Khan and Nizami, 2020) | Urdu | https://github.com/MuhammadYaseenKhan/Urdu-Sentiment-Corpus |
| Pashtu Text Sentiment Analysis Dataset | Pashto | https://data.mendeley.com/datasets/s9k7dk9sc6/1 |
| Pashto English Bilingual Sentiment Corpus | Pashto | https://www.kaggle.com/datasets/farhadkhan66/pashto-translated-corpus |

Merge rules: Pashto "Mixed" and "Ambiguous" rows were dropped. Urdu tweets had no sentiment labels, so I made **weak labels from the emoji score** (below 0 = negative, 0 to 0.25 = neutral, above 0.25 = positive) and used 7,000 tweets per class.

## Results (test set, 20% split)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 0.498 | 0.496 |
| **SVM (TF-IDF char 2-5 grams)** | **0.568** | **0.568** |
| Shallow neural network (MLP) | 0.549 | 0.548 |

On clean data only (without the emoji-labeled tweets): **SVM 0.631**, XLM-RoBERTa 0.620.

SVM accuracy by source: Roman Urdu 0.647, Pashto (Mendeley) 0.617, Pashto 600 0.667, Urdu human-labeled 0.496 (only about 140 test rows), Urdu emoji-labeled 0.465.

A separate Pashto model gave 0.667 vs 0.619 for the combined model, so the final system uses a language detector and a separate Pashto model.

## Important findings and limits
- **Label leakage:** my first XLM-RoBERTa run reached 0.97 on the emoji-labeled tweets. The labels came from the same emojis that were left in the text, so the model just read the emoji. This is not real understanding. I found it and report the clean numbers above.
- **Weak labels:** emoji-based labels are noisy. This limits the score on Urdu.
- **No large labeled review dataset** exists for Urdu and Pashto. The training text is tweets, comments, and news-style sentences, not product reviews. Short product reviews in Urdu and Pashto are sometimes wrong.
- Language detection is simple (it checks the script and a few Pashto-only letters).
- Accuracy is far from 90%. Better labels are the main improvement needed.

## Run it yourself
1. Install: `pip install -r requirements.txt`
2. Start: `python app.py`

Train the models with `notebook.ipynb` (made in Google Colab).

## Credits
Please cite the dataset authors listed above.

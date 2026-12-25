# Twitter Sentiment Analysis

Cleans, explores and classifies about 72,000 tweets about 32 brands and games as positive, neutral or negative.

**Result:** 63% accuracy on 14,332 held-out tweets. Always guessing the most common class would score 42%.

## How it works

1. **Cleaning:** removed empty and duplicate rows, URLs, punctuation and stop words, then lemmatised the text (NLTK).
2. **Exploration:** sentiment by brand and industry, VADER sentiment scores and word clouds.
3. **Model:** TF-IDF features and logistic regression, tuned with `GridSearchCV` over 27 settings.

## What I would change

- The model uses only 1,000 single-word features. A larger vocabulary, word pairs or a pretrained language model should improve it.
- The dataset contains near-identical tweets. They should be kept on the same side of the split, so the test stays fair.

## Run it

```bash
pip install "pandas<3" numpy matplotlib seaborn plotly wordcloud nltk scikit-learn jupyter
python -m nltk.downloader stopwords wordnet omw-1.4 vader_lexicon
jupyter notebook twitter_sentiment.ipynb
```

`twitter_training.csv` comes from [Twitter entity sentiment analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) on Kaggle. The tweets are real, so some contain strong language. A learning project from 2023.

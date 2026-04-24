# Stock Sentiment Analysis Using Machine Learning

A end-to-end quantitative finance project that combines **NLP-based sentiment analysis** of New York Times news articles with **technical stock indicators** to predict daily stock price movement direction and generate automated Buy/Sell/Hold trading signals.

---

## What This Project Does

Markets move on information — and news is one of the fastest carriers of that information. This project asks a simple but powerful question: *can the sentiment of today's news predict whether a stock goes up or down tomorrow?*

To answer it, the project builds a full pipeline — from scraping NYT headlines, cleaning and scoring them for sentiment, merging with historical stock data, training multiple ML classifiers, and finally generating actionable trading signals with real portfolio performance metrics.

---

## Pipeline Overview

```
NYT Archive API → NLP Preprocessing → Sentiment Scoring → Feature Engineering
       ↓
   Merge with Stock Data (yfinance)
       ↓
   Train 5 ML Classifiers → ROC-AUC Evaluation
       ↓
   Generate Buy / Sell / Hold Signals
       ↓
   Compute Sharpe Ratio, Max Drawdown, Win Ratio
```

---

## Data Sources

| Source | Details |
|--------|---------|
| NYT Archive API | News headlines from 2022–2024 across 13 curated sections |
| yfinance | GOOG historical OHLCV stock data (2022–2024) |

**13 NYT sections filtered:** Business Day, Technology, U.S., World, International Home, Your Money, Real Estate, Magazine, T Magazine, Times Insider, New York, Corrections, Obituaries

---

## How It Works

### Step 1 — Data Collection
News headlines are fetched month-by-month from the **NYT Archive API** for years 2022–2023 (training) and Jan–May 2024 (testing). Stock price data for GOOG is downloaded via `yfinance`.

### Step 2 — NLP Preprocessing
Each headline goes through a full NLP cleaning pipeline:
- **Punctuation removal** and **regex cleaning**
- **Tokenisation** using NLTK `word_tokenize`
- **Stopword removal**
- **Stemming** using Porter Stemmer
- **Lemmatisation** using WordNet Lemmatizer with POS tagging

### Step 3 — Sentiment Scoring
Two sentiment libraries are applied to each processed headline:

**VADER** (via NLTK SentimentIntensityAnalyzer):
- Extracts `Positive`, `Negative`, `Neutral`, and `Compound` scores
- Rule-based, optimised for news and social media text

**TextBlob**:
- Extracts `Polarity` (positive/negative, -1 to +1)
- Extracts `Subjectivity` (opinion vs fact, 0 to 1)

This gives **6 sentiment features** per day of news.

### Step 4 — Feature Engineering
Stock data is enriched with **rolling technical indicators** across 5 time windows (2, 5, 60, 250, 500 days):
- Rolling Mean
- Rolling Standard Deviation
- Momentum

Combined with OHLCV data and sentiment scores, this produces a **23-feature predictor matrix**.

The target label is binary: **1 (price goes Up tomorrow)** or **0 (price goes Down)**.

### Step 5 — Model Training
An **80/20 train-test split** is applied. Features are standardised using `StandardScaler`. Five classifiers are trained and compared:

| Model | Library |
|-------|---------|
| Linear Discriminant Analysis (LDA) | scikit-learn |
| Logistic Regression | scikit-learn |
| Support Vector Machine (SVM) | scikit-learn |
| Random Forest (200 estimators) | scikit-learn |
| Neural Network / MLP | scikit-learn |

Each model is evaluated using **Accuracy, Precision (weighted), Classification Report**, and **ROC-AUC curve**.

### Step 6 — Ensemble Signal Generation
Predictions from all 5 models are combined using a **weighted ensemble** approach. The final prediction is thresholded at 0.5 to produce a binary signal, from which **Buy / Sell / Hold** trading signals are derived based on cumulative label changes.

### Step 7 — Portfolio Performance Metrics
The strategy is backtested on Jan–May 2024 data with the following metrics computed:

- **Sharpe Ratio** — risk-adjusted return
- **Maximum Drawdown** — worst peak-to-trough loss
- **Win Ratio** — percentage of profitable trades
- **Cumulative Return** — overall portfolio growth
- **Portfolio Total Return** vs GOOG buy-and-hold return vs S&P 500 return

---

## Tech Stack

| Tool / Library | Purpose |
|----------------|---------|
| Python | Core language |
| NLTK | Tokenisation, lemmatisation, stopwords, VADER |
| TextBlob | Polarity and subjectivity scoring |
| Scikit-learn | ML models, train-test split, StandardScaler, ROC-AUC |
| Pandas | Data manipulation and merging |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Visualisation — price plots, ROC curves, Buy/Sell signals |
| BeautifulSoup | HTML parsing (web scraping support) |
| yfinance | Live stock data |
| Transformers (HuggingFace) | Imported for extended sentiment model support |
| tqdm | Progress bars for API loops |

---

## Key Numbers

- **2 years** of NYT training data (2022–2023)
- **13 NYT sections** filtered for relevance
- **6 sentiment features** extracted per article (VADER × 4 + TextBlob × 2)
- **23 total predictor features** fed into classifiers
- **5 ML models** trained, evaluated, and ensembled
- **80/20 train-test split**
- Backtested on **5 months** of unseen data (Jan–May 2024)

---

## Project Structure

```
stock-sentiment-analysis/
│
├── Stock_Sentiment_Analysis_By_AMIT_GOGIA_21115013__EE.ipynb   # Main notebook
├── nyt_articles.csv          # Scraped and preprocessed NYT headlines
├── sp500_jan_2023.csv        # GOOG stock data with labels
├── merged_df.csv             # Merged sentiment + stock dataset
└── README.md
```

---

## How to Run

1. Clone the repository
2. Install dependencies:
```bash
pip install yfinance pandas numpy matplotlib seaborn scikit-learn nltk textblob vaderSentiment transformers tqdm
```
3. Download NLTK data (run once):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('vader_lexicon')
nltk.download('averaged_perceptron_tagger')
```
4. Add your NYT API key in the designated cell
5. Run all cells sequentially

> **Note:** NYT API has a rate limit of ~12 seconds per request. Full data collection may take some time.

---

## Author

**Amit Gogia** | 21115013 | B.Tech Electrical Engineering, IIT Roorkee

# Gerekli kütüphaneler
from datasets import load_dataset
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

# NLTK için gerekli veriler
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('vader_lexicon')

# Dataset'i yükle
dataset = load_dataset("sathya0901/twitter_sentimental_analysis")

# Tokenization ve Lemmatization için fonksiyon
lemmatizer = WordNetLemmatizer()


def preprocess_text(tweet_text):
    # Tokenize
    word_tokens = word_tokenize(tweet_text)

    # Stopwords (gereksiz kelimeler) ve noktalama işaretlerini çıkar
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word.lower() for word in word_tokens if word.isalpha() and word.lower() not in stop_words]

    # Lemmatization
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]

    return lemmatized_tokens


# Duygu analizi için fonksiyon
def analyze_sentiment(tweet_text):
    sia = SentimentIntensityAnalyzer()
    sentiment_score = sia.polarity_scores(tweet_text)
    return sentiment_score


# Dataset'teki her bir örnek üzerinde işlemleri uygulama
for example in dataset['train']:
    tweet_text = example['text']  # Text için 'tweet_text' ismini kullandık

    # Tokenization ve Lemmatization işlemi
    lemmatized_tokens = preprocess_text(tweet_text)

    # Sentiment Analysis (Duygu analizi)
    sentiment = analyze_sentiment(tweet_text)

    # Sonuçları yazdırma
    print(f"Original Text: {tweet_text}")
    print(f"Tokens: {lemmatized_tokens}")
    print(f"Sentiment: {sentiment}")
    print("-" * 50)

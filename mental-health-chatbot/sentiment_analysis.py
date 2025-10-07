# Simple sentiment analysis using textblob
from textblob import TextBlob

def analyze_sentiment(text: str):
    blob = TextBlob(text)
    return blob.sentiment.polarity, blob.sentiment.subjectivity

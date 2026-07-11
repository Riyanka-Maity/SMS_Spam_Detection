import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VECTORIZER_PATH = BASE_DIR / 'vectorizer.pkl'
MODEL_PATH = BASE_DIR / 'model.pkl'

if not VECTORIZER_PATH.exists() or not MODEL_PATH.exists():
    st.title("Email/SMS Spam Classifier")
    st.error('Missing model files. Run train_model.py first to create vectorizer.pkl and model.pkl.')
    st.stop()

with VECTORIZER_PATH.open('rb') as f:
    tfidf = pickle.load(f)
with MODEL_PATH.open('rb') as f:
    model = pickle.load(f)

st.title("Email/SMS Spam Classifier")

input_sms = st.text_area("Enter the message")

if st.button('Predict'):

    # 1. preprocess
    transformed_sms = transform_text(input_sms)
    # 2. vectorize
    vector_input = tfidf.transform([transformed_sms])
    # 3. predict
    result = model.predict(vector_input)[0]
    # 4. Display
    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")

import pickle
import string
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

nltk.download('punkt')
nltk.download('stopwords')

DATA_PATH = Path('spam.csv')
VECTORIZER_PATH = Path('vectorizer.pkl')
MODEL_PATH = Path('model.pkl')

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

    return ' '.join(y)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f'{DATA_PATH} not found in project root')

    df = pd.read_csv(DATA_PATH, encoding='latin-1')
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df.rename(columns={'v1': 'target', 'v2': 'text'})
    df = df.loc[:, ['target', 'text']]

    df['text'] = df['text'].astype(str)
    df['transformed_text'] = df['text'].apply(transform_text)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df['target'])

    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['transformed_text'])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

    mnb = MultinomialNB()
    mnb.fit(X_train, y_train)

    y_pred = mnb.predict(X_test)
    print('Validation accuracy:', accuracy_score(y_test, y_pred))

    pickle.dump(tfidf, VECTORIZER_PATH.open('wb'), protocol=pickle.HIGHEST_PROTOCOL)
    pickle.dump(mnb, MODEL_PATH.open('wb'), protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved {VECTORIZER_PATH} and {MODEL_PATH}')


if __name__ == '__main__':
    main()

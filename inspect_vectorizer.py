import pickle
from pathlib import Path

p = Path('vectorizer.pkl')
obj = pickle.load(p.open('rb'))
print('class', type(obj))
print('dict keys', list(obj.__dict__.keys()))
for key in ['vocabulary_', 'idf_', 'stop_words_', '_tfidf', 'norm']:
    print(key, hasattr(obj, key), getattr(obj, key, None))
if hasattr(obj, '_tfidf'):
    print('_tfidf class', type(obj._tfidf))
    print('_tfidf dict keys', list(obj._tfidf.__dict__.keys()))

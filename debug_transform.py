import pickle
from pathlib import Path
from sklearn.utils.validation import check_is_fitted

p = Path('vectorizer.pkl')
obj = pickle.load(p.open('rb'))
print('sklearn version:', __import__('sklearn').__version__)
print('vectorizer class', type(obj))
print('has _tfidf', hasattr(obj, '_tfidf'))
print('tfidf type', type(obj._tfidf))
print('tfidf attrs', list(obj._tfidf.__dict__.keys()))
print('tfidf idf_ present', hasattr(obj._tfidf, 'idf_'))
print('tfidf n_features_in_', getattr(obj._tfidf, 'n_features_in_', None))
try:
    check_is_fitted(obj._tfidf)
    print('check_is_fitted OK on _tfidf')
except Exception as exc:
    print('check_is_fitted failed:', type(exc).__name__, exc)

try:
    X = obj.transform(['hello world'])
    print('transform ok shape', X.shape)
except Exception as exc:
    print('transform failed:', type(exc).__name__, exc)
    import traceback
    traceback.print_exc()

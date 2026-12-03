"""Train-only outlier clipping for continuous features."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, indices=(), multiplier=1.5):
        self.indices = indices
        self.multiplier = multiplier

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.lower_ = np.full(X.shape[1], -np.inf)
        self.upper_ = np.full(X.shape[1], np.inf)
        for i in self.indices:
            q1, q3 = np.percentile(X[:, i], [25, 75])
            if q3 > q1:
                self.lower_[i] = q1 - self.multiplier * (q3-q1)
                self.upper_[i] = q3 + self.multiplier * (q3-q1)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)], dtype=object)

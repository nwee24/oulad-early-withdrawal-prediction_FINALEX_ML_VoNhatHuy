"""Custom transformer và bộ hiệu chỉnh dùng trong pipeline (chỉ cần import module này để tải joblib)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression


class ClusterAdder(BaseEstimator, TransformerMixin):
    """Thêm one-hot nhãn cụm (từ KMeans đã fit) vào ma trận đặc trưng."""
    def __init__(self, kmeans, behavior_idx, n_clusters):
        self.kmeans = kmeans
        self.behavior_idx = behavior_idx
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        c = self.kmeans.predict(X[:, self.behavior_idx])
        return np.hstack([X, np.eye(self.n_clusters)[c]])


class SigmoidCalibrator(BaseEstimator):
    """Hiệu chỉnh xác suất mượt (Platt / Sigmoid) trên logit của điểm thô."""
    def __init__(self, C=1e6, eps=1e-4):
        self.C = C
        self.eps = eps

    def _to_logit(self, scores):
        s = np.clip(np.asarray(scores, dtype=float), self.eps, 1.0 - self.eps)
        return np.log(s / (1.0 - s)).reshape(-1, 1)

    def fit(self, scores, y):
        X_logit = self._to_logit(scores)
        self.lr_ = LogisticRegression(C=self.C, max_iter=1000)
        self.lr_.fit(X_logit, np.asarray(y, dtype=int))
        return self

    def predict(self, scores):
        X_logit = self._to_logit(scores)
        return self.lr_.predict_proba(X_logit)[:, 1]

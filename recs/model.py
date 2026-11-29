import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, POSITION


class Ranker:
    """Pointwise ranker: P(save or apply | user state, job, slot).

    The slot is a training feature so the model can explain away position bias (slot 1 gets more
    taps just for being first). At scoring time every job gets slot 1, so jobs are compared as if
    they were all shown in the same place.
    """

    def __init__(self, kind: str = "logreg"):
        self.kind = kind
        if kind == "logreg":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        elif kind == "gbdt":
            self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                        random_state=0)
        else:
            raise ValueError(kind)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ranker":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probability with the real slot - for checking calibration on logged data."""
        return self.model.predict_proba(X)[:, 1]

    def score(self, X: np.ndarray) -> np.ndarray:
        X = X.copy()
        X[:, POSITION] = 1
        return self.model.predict_proba(X)[:, 1]

    def coefficients(self) -> dict[str, float] | None:
        if self.kind != "logreg":
            return None
        coef = self.model[-1].coef_[0]
        return {name: round(float(c), 3) for name, c in zip(FEATURES, coef, strict=True)}

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "Ranker":
        return joblib.load(path)

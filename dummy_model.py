import numpy as np

class DummyModel:
    def __init__(self):
        self.coef = None
        self.intercept = None

    def predict(self, X):
        X = np.array(X)
        return X.dot(self.coef) + self.intercept

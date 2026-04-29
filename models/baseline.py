import numpy as np


class NaiveBaseline:
    def __init__(self, strategy='last'):
        self.strategy = strategy
        self.last_value = None
        self.mean_value = None
        self.drift_slope = None

    def fit(self, y_train):
        y = np.array(y_train, dtype=np.float64)
        self.last_value = y[-1]
        self.mean_value = np.mean(y[-min(len(y), 30):])
        if len(y) > 1:
            self.drift_slope = (y[-1] - y[0]) / (len(y) - 1)
        else:
            self.drift_slope = 0.0
        return self

    def predict(self):
        if self.strategy == 'last':
            return float(self.last_value)
        elif self.strategy == 'mean':
            return float(self.mean_value)
        elif self.strategy == 'drift':
            return float(self.last_value + self.drift_slope)
        return float(self.last_value)

import numpy as np

class MSE:
    def loss(self, y_true, y_pred):
        return np.mean(np.power(y_true - y_pred, 2))

    def gradient(self, y_true, y_pred):
        return 2 * (y_pred - y_true) / y_true.size

class SoftmaxCrossEntropy:
    def loss(self, y_true, logits):
        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        self.softmax = exps / np.sum(exps, axis=1, keepdims=True)
        return -np.sum(y_true * np.log(self.softmax + 1e-9)) / y_true.shape[0]

    def gradient(self, y_true, logits):
        return (self.softmax - y_true) / y_true.shape[0]
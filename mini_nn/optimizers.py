import numpy as np

class Optimizer:
    def update(self, layers):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr = lr
        self.momentum = momentum
        self.velocity = {}

    def update(self, layers):
        for i, layer in enumerate(layers):
            if not layer.params: continue
            if i not in self.velocity:
                self.velocity[i] = {k: np.zeros_like(v) for k, v in layer.params.items()}
            
            for key in layer.params:
                self.velocity[i][key] = self.momentum * self.velocity[i][key] - self.lr * layer.grads[key]
                layer.params[key] += self.velocity[i][key]

class Momentum(SGD):
    def __init__(self, lr=0.01, momentum=0.9):
        super().__init__(lr, momentum)

class Adam(Optimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, layers):
        self.t += 1
        for i, layer in enumerate(layers):
            if not layer.params: continue
            if i not in self.m:
                self.m[i] = {k: np.zeros_like(v) for k, v in layer.params.items()}
                self.v[i] = {k: np.zeros_like(v) for k, v in layer.params.items()}
            
            for key in layer.params:
                self.m[i][key] = self.beta1 * self.m[i][key] + (1 - self.beta1) * layer.grads[key]
                self.v[i][key] = self.beta2 * self.v[i][key] + (1 - self.beta2) * (layer.grads[key]**2)
                
                m_hat = self.m[i][key] / (1 - self.beta1**self.t)
                v_hat = self.v[i][key] / (1 - self.beta2**self.t)
                
                layer.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
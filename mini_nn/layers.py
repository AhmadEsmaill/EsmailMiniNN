import numpy as np
from .base import Layer

class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        # He Initialization
        self.params['W'] = np.random.randn(input_size, output_size) * np.sqrt(2. / input_size)
        self.params['b'] = np.zeros((1, output_size))

    def forward(self, input_data):
        self.input = input_data
        return np.dot(self.input, self.params['W']) + self.params['b']

    def backward(self, output_gradient):
        self.grads['W'] = np.dot(self.input.T, output_gradient)
        self.grads['b'] = np.sum(output_gradient, axis=0, keepdims=True)
        return np.dot(output_gradient, self.params['W'].T)

class Dropout(Layer):
    def __init__(self, rate):
        super().__init__()
        self.rate = rate
        self.mask = None

    def forward(self, input_data):
        if not self.training:
            return input_data
        self.mask = np.random.binomial(1, 1 - self.rate, size=input_data.shape) / (1 - self.rate)
        return input_data * self.mask

    def backward(self, output_gradient):
        return output_gradient * self.mask

class BatchNormalization(Layer):
    def __init__(self, dim, epsilon=1e-8, momentum=0.9):
        super().__init__()
        self.epsilon = epsilon
        self.momentum = momentum
        # بارامترات قابلة للتعلم
        self.params['gamma'] = np.ones((1, dim))
        self.params['beta'] = np.zeros((1, dim))
        # قيم إحصائية يتم الحفاظ عليها للاختبار
        self.running_mean = np.zeros((1, dim))
        self.running_var = np.ones((1, dim))

    def forward(self, x):
        if self.training:
            mean = np.mean(x, axis=0, keepdims=True)
            var = np.var(x, axis=0, keepdims=True)
            
            # تحديث المتوسط والتباين التراكمي للاستخدام في predict
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
            
            self.x_centered = x - mean
            self.std_inv = 1.0 / np.sqrt(var + self.epsilon)
            self.x_hat = self.x_centered * self.std_inv
        else:
            self.x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
        
        return self.params['gamma'] * self.x_hat + self.params['beta']

    def backward(self, dout):
        batch_size = dout.shape[0]
        self.grads['gamma'] = np.sum(dout * self.x_hat, axis=0, keepdims=True)
        self.grads['beta'] = np.sum(dout, axis=0, keepdims=True)
        
        dx_hat = dout * self.params['gamma']
        dvar = np.sum(dx_hat * self.x_centered * -0.5 * self.std_inv**3, axis=0, keepdims=True)
        dmean = np.sum(dx_hat * -self.std_inv, axis=0, keepdims=True) + dvar * np.mean(-2.0 * self.x_centered, axis=0, keepdims=True)
        
        dx = (dx_hat * self.std_inv) + (dvar * 2.0 * self.x_centered / batch_size) + (dmean / batch_size)
        return dx
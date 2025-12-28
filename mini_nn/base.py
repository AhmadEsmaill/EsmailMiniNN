import numpy as np

class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {} 
        self.training = True

    def forward(self, input_data):
        raise NotImplementedError

    def backward(self, output_gradient):
        raise NotImplementedError
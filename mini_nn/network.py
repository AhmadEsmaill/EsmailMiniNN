class NeuralNetwork:
    def __init__(self):
        self.layers = []
        self.loss_function = None

    def add(self, layer):
        self.layers.append(layer)

    def set_loss(self, loss_class):
        self.loss_function = loss_class

    def predict(self, x, training=False):
        output = x
        for layer in self.layers:
            layer.training = training
            output = layer.forward(output)
        return output

    def train_step(self, x, y, optimizer):
        y_pred = self.predict(x, training=True)
        loss = self.loss_function.loss(y, y_pred)
        
        grad = self.loss_function.gradient(y, y_pred)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        
        optimizer.update(self.layers)
        return loss
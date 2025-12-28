import numpy as np

class Trainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def fit(self, x_train, y_train, epochs=10, batch_size=32):
        for epoch in range(epochs):
            indices = np.random.permutation(len(x_train))
            x_shf = x_train[indices]
            y_shf = y_train[indices]
            
            losses = []
            for i in range(0, len(x_train), batch_size):
                x_batch = x_shf[i:i+batch_size]
                y_batch = y_shf[i:i+batch_size]
                loss = self.model.train_step(x_batch, y_batch, self.optimizer)
                losses.append(loss)
            
            print(f"Epoch {epoch+1}/{epochs} - Loss: {np.mean(losses):.4f}")

class HyperparameterTuner:
    def __init__(self, model_builder_fn):
        self.model_builder_fn = model_builder_fn

    def search(self, x, y, lrs=[0.01, 0.001]):
        for lr in lrs:
            print(f"Testing learning rate: {lr}")
            pass
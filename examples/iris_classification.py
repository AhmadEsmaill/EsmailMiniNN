import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from mini_nn.network import NeuralNetwork
from mini_nn.layers import Dense
from mini_nn.activations import ReLU
from mini_nn.losses import SoftmaxCrossEntropy
from mini_nn.optimizers import SGD

iris = load_iris()
X, y = iris.data, iris.target.reshape(-1, 1)

encoder = OneHotEncoder(sparse_output=False)
y_onehot = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = NeuralNetwork()
model.add(Dense(4, 8))
model.add(ReLU())
model.add(Dense(8, 3))  
model.set_loss(SoftmaxCrossEntropy())

optimizer = SGD(lr=0.1, momentum=0.9)

print("Starting training on real Iris data...")
for epoch in range(101):
    loss = model.train_step(X_train, y_train, optimizer)
    
    if epoch % 20 == 0:
        predictions = model.predict(X_test)
        acc = np.mean(np.argmax(predictions, axis=1) == np.argmax(y_test, axis=1))
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Test Accuracy: {acc*100:.2f}%")

print("\nTraining Complete!")
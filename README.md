***

# EsmailMiniNN: Minimalist Neural Network Framework

**EsmailMiniNN** is an educational, deep-learning-from-scratch library built using **Python** and **NumPy**. It is designed to mimic the architecture of industry-standard libraries like *PyTorch* and *TensorFlow*, but with a focus on simplicity and transparency to help developers understand the internal mechanics of neural networks.

## 🎯 Project Objectives
- **Core Understanding:** Implementation of the Forward and Backward propagation flow.
- **Mathematics of DL:** Manual derivation and implementation of partial derivatives (Gradients) for weights and biases.
- **Optimization:** Understanding how different algorithms like **SGD**, **Momentum**, and **Adam** update parameters.
- **Architecture Design:** Building a modular framework where layers, activations, and losses can be stacked flexibly.

## 📁 Directory Structure
```text
EsmailMiniNN/
├── mini_nn/                  # Core Library Folder
│   ├── __init__.py           # Package initialization
│   ├── base.py               # Abstract Base Class for Layers
│   ├── layers.py             # Dense, Dropout, BatchNormalization
│   ├── activations.py        # ReLU, Sigmoid, Tanh, Softmax
│   ├── losses.py             # MSE, SoftmaxCrossEntropy
│   ├── optimizers.py         # SGD, Adam, Momentum
│   ├── network.py            # NeuralNetwork Class (Model Container)
│   └── trainer.py            # Trainer and Hyperparameter Tuning
├── examples/                 # Practical use cases
│   └── iris_classification.py
├── requirements.txt          # Minimal dependencies (NumPy)
└── README.md                 # Project Documentation
```

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the required dependencies:
```bash
# Clone the project
git clone https://github.com/AhmadEsmaill/EsmailMiniNN.git
cd EsmailMiniNN

# Install dependencies
pip install -r requirements.txt
```

### 2. Basic Usage
Creating a network with **EsmailMiniNN** is intuitive:

```python
import numpy as np
from mini_nn import NeuralNetwork, Dense, ReLU, SoftmaxCrossEntropy, SGD

# 1. Initialize the model
model = NeuralNetwork()

# 2. Add layers
model.add(Dense(input_size=4, output_size=16))
model.add(ReLU())
model.add(Dense(16, 3)) # Output layer for 3 classes

# 3. Set Loss Function
model.set_loss(SoftmaxCrossEntropy())

# 4. Train the model
optimizer = SGD(lr=0.01, momentum=0.9)
loss = model.train_step(x_batch, y_batch, optimizer)
```

## 🛠 Implemented Features

| Category | Components |
| :--- | :--- |
| **Layers** | `Dense` (Affine), `Dropout`, `BatchNormalization` |
| **Activations** | `ReLU`, `Sigmoid`, `Tanh`, `Softmax` |
| **Optimizers** | `SGD`, `Momentum`, `Adam` |
| **Loss Functions** | `MeanSquaredError (MSE)`, `SoftmaxCrossEntropy` |
| **Training** | `Trainer`, `HyperparameterTuner` |

## 📊 Performance Testing
The library was tested on the **Iris Dataset** and the **MNIST Digits** dataset. 
- **Iris Results:** Achieved ~98% accuracy within 100 epochs using the `SGD` optimizer and `ReLU` activations.
- **Gradient Check:** Backpropagation gradients were verified to ensure the mathematical correctness of the chain rule implementation.

## 📝 Key Lessons Learned
- Handling **Numerical Stability** (e.g., using max subtraction in Softmax).
- Importance of **Weight Initialization** (He Initialization) for preventing vanishing/exploding gradients.
- How **Batch Normalization** significantly accelerates convergence.

---
**Author:** [Ahmad Esmail]  
**Course:** Neural Networks & Deep Learning  
**Environment:** Python 3.x, NumPy 1.20+
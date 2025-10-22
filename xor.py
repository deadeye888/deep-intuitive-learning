import numpy as np 
import pandas as pd 

def sigmoid(z):
    return 1/(1+np.exp(-z))

def d_sigmoid(z):
    return z*(1-z)

def mse(y_pred, y):
    return np.mean((y_pred-y)**2)

class MLP:
    def __init__(self, input_size, hidden_size, output_size, lr):
        self.W1 = np.random.randn(input_size, hidden_size) 
        self.W2 = np.random.randn(hidden_size, output_size)
        self.B1 = np.zeros((1, hidden_size))
        self.B2 = np.zeros((1, output_size))
        self.lr = lr

    def forward(self, X, y):
        self.z1 = np.dot(X, self.W1) + self.B1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.B2
        self.a2 = sigmoid(self.z2)
        loss = mse(self.a2, y)
        return loss

    def backward(self, X, y):
        batch_size = X.shape[1]

        delta2 = 2 * (self.a2-y) * (d_sigmoid(self.a2)) / batch_size
        delta1 = np.dot(delta2, self.W2.T) * d_sigmoid(self.a1)
        d_W2 = np.dot(self.a1.T, delta2)
        d_W1 = np.dot(X.T, delta1)
        d_B1 = np.sum(delta1, axis=0, keepdims=True)
        d_B2 = np.sum(delta2, axis=0, keepdims=True)

        self.W2 -= d_W2 * self.lr
        self.W1 -= d_W1 * self.lr
        self.B2 -= d_B2 * self.lr
        self.B1 -= d_B1 * self.lr

        return d_W2.mean(), d_W1.mean()

X = np.array([
    [0,0],
    [1,0],
    [1,1],
    [0,1]])
y = np.array(
    [[0],[1],[0],[1]])

mlp = MLP(2, 2, 1, 0.1)
for i in range(10000):
    loss = mlp.forward(X, y)
    g1, g2 = mlp.backward(X, y)

    if i % 1000 == 0:
        print(f"Epoch: {i}, Loss: {loss}, G1: {g1}, G2: {g2}")
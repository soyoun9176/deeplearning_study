#imports
import numpy as np
from activation_function import ActivationFunction

def softmax_trash(x:np.ndarray) -> np.ndarray:
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)

def softmax(x:np.ndarray) -> np.ndarray:
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)




class basic_3_layer_network:
    def __init__(self, W1: np.ndarray, B1: np.ndarray, W2: np.ndarray, B2: np.ndarray, W3: np.ndarray, B3: np.ndarray):
        self.W1 = W1
        self.B1 = B1
        self.W2 = W2
        self.B2 = B2
        self.W3 = W3
        self.B3 = B3

        # A more standard and working architecture: 2 -> 3 -> 2 -> 2
        # W1:(2,3), B1:(3,) -> W2:(3,2), B2:(2,) -> W3:(2,2), B3:(2,)
        if W1.shape != (2, 3) or B1.shape != (3,) or \
           W2.shape != (3, 2) or B2.shape != (2,) or \
           W3.shape != (2, 2) or B3.shape != (2,):
           raise ValueError("Weight or bias arguments have incorrect shapes for a 2->3->2->2 network.")
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # Input x should be a 1D array with 2 elements
        if x.shape != (2,):
            raise ValueError(f"Input argument must have shape (2,), but got {x.shape}")

        A1 = np.dot(x, self.W1) + self.B1
        Z1 = ActivationFunction.sigmoid(A1)
        A2 = np.dot(Z1, self.W2) + self.B2
        Z2 = ActivationFunction.sigmoid(A2)
        A3 = np.dot(Z2, self.W3) + self.B3
        Y = softmax(A3)  # Using softmax for the output layer
        return Y


x = np.array([1.0, 0.5])
W1 = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
B1 = np.array([0.1, 0.2, 0.3])
W2 = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
B2 = np.array([0.1, 0.2])
W3 = np.array([[0.1, 0.3], [0.2, 0.4]])
B3 = np.array([0.1, 0.2])

network = basic_3_layer_network(W1, B1, W2, B2, W3, B3)
y = network.forward(x)
print(y)  # Output
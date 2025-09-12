# imports
import numpy as np

class ActivationFunction:
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def step(x):
        y = x > 0
        return y.astype(int)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    

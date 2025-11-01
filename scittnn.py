import ttnn
from sklearn.neural_network import MLPClassifier
import numpy as np
import torch

class TTMLPRegressor:
    def __init__(self, device, scikit_model: MLPClassifier):
        self.weights = []
        self.biases = []
        self.activations = []
        self.device = device
        activation = scikit_model.activation

        for i, (weight, bias) in enumerate(zip(scikit_model.coefs_, scikit_model.intercepts_)):
            w = ttnn.from_torch(torch.tensor(weight), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            b = ttnn.from_torch(torch.tensor(bias), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

            self.weights.append(w)
            self.biases.append(b)

            self.activations.append(activation if i < len(scikit_model.coefs_) - 1 else 'identity')

    # Returns a ttnn tensor
    def forward(self, x):
        x = ttnn.from_torch(torch.tensor(x), device=self.device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = ttnn.matmul(x, w) + b

            activation = self.activations[i]
            if activation == 'identity':
                pass
            elif activation == 'logistic':
                x = ttnn.sigmoid(x)
            elif activation == 'tanh':
                x = ttnn.tanh(x)
            elif activation == 'relu':
                x = ttnn.relu(x)
            else:
                raise ValueError(f"Unsupported activation function: {self.activation}")
        return x


    def predict(self, x):
        x = self.forward(x)
        return ttnn.typecast(x, ttnn.float32).cpu().to_numpy()


class TTMLPClassifier:
    def __init__(self, device, scikit_model: MLPClassifier):
        self.regressor = TTMLPRegressor(device, scikit_model)
        self.classes = scikit_model.classes_

    def forward(self, x):
        prob = self.regressor.forward(x)
        prob = ttnn.softmax(prob, dim=-1)
        if prob.shape[1] == 1:
            return np.concatenate([1 - prob, prob], axis=1)
        return prob

    def predict(self, x):
        probs = self.predict_proba(x)
        pred = np.argmax(probs, axis=1)
        return [self.classes[n] for n in pred]

    def predict_proba(self, x):
        y = self.forward(x)
        return ttnn.typecast(y, ttnn.float32).cpu().to_numpy()

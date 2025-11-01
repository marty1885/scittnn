from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import scittnn
import ttnn
import time

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, train_size=0.8, random_state=42)

# This model size is absurd for MNIST, but serves to illustrate performance differences
clf = MLPClassifier(hidden_layer_sizes=(2048, 2048), max_iter=500, alpha=0.0001, solver='adam')
clf.fit(X_train, y_train)

def accuracy(pred, y):
    return sum(pred == y) / len(y)

scikit_start = time.perf_counter()
pred = clf.predict(X_test)
scikit_end = time.perf_counter()
print(f"scikit-learn accuracy: {accuracy(pred, y_test)}")
print(f"scikit-learn prediction time: {scikit_end - scikit_start:.6f} seconds")

device = ttnn.open_device(device_id=0)
model = scittnn.TTMLPClassifier(device, clf)

# Ignore the first prediction time for fair comparison (Kernel compilation time)
_ = model.predict(X_test)
ttnn_start = time.perf_counter()
pred_tt = model.predict(X_test)
ttnn_end = time.perf_counter()
print(f"scittnn accuracy: {accuracy(pred_tt, y_test)}")
print(f"scittnn prediction time: {ttnn_end - ttnn_start:.6f} seconds")
print(f"Speedup: {(scikit_end - scikit_start) / (ttnn_end - ttnn_start):.2f}x")


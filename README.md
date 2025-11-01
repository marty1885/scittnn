# scittnn

> [!NOTE]
> This is not official Tenstorrent software despite the author is an employee of Tenstorrent

Convert and run your scikit-learn `MLPClassifier` and `MLPRegressor` models on Tenstorrent's hardware. 

## How it works

* Grabs weights from the sklearn model
* Convert into TTNN tensors
* Execute same same operations over TTNN
* Convert back to numpy arrays
* Provides a lite Python wrapper with the same API as scikit-learn if you need it

## Examples

```python
clf = MLPClassifier(solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(32, 32), random_state=1)
clf.fit(x, y)

model = scittnn.TTMLPClassifier(device, clf)
preds = model.predict(x)
print("Classifier predictions:", preds)
```

See the examples folder for more. See the following example output for performance comparison of infering MNIST with model shape (2048, 2048), which is an absurd model size for MNIST, but useful for benchmarking.

```
scikit-learn accuracy: 0.9805555555555555
scikit-learn prediction time: 0.022970 seconds
scittnn accuracy: 0.9805555555555555
scittnn prediction time: 0.000940 seconds
Speedup: 24.44x
```````

To run the examples, execute:

```bash
python -m examples.mnist
```

> [!NOTE]
> Due to the hardware using BFlaot16 natively, numerial results will differ and may not be the best for very sensitive models. But classification accuracy should be similar.



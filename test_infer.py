from sklearn.neural_network import MLPClassifier, MLPRegressor
import scittnn
import ttnn

def test_classifier(device):
    x = [[0., 0.], [1., 1.], [2., 2.], [3., 3.]]
    y = [0, 1, 2, 3]

    clf = MLPClassifier(solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(32, 32), random_state=1)
    clf.fit(x, y)

    model = scittnn.TTMLPClassifier(device, clf)
    preds = model.predict(x)
    print("Classifier predictions:", preds)

device = ttnn.open_device(device_id=0)
test_classifier(device)

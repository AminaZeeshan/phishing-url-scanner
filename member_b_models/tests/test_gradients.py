import numpy as np
from member_b_models.models.logistic_regression import LogisticRegression
from member_b_models.models.neural_network import MLP


def _relative_error(analytic, numeric):
    return np.linalg.norm(analytic-numeric) / max(np.linalg.norm(analytic)+np.linalg.norm(numeric), 1e-12)


def test_logistic_gradient_check():
    X = np.array([[0.2, -0.4], [1.0, 0.3], [-0.5, 0.8]])
    y = np.array([0, 1, 1])
    model = LogisticRegression(l2=0.03)
    model.initialize_parameters(2)
    model.weights[:] = np.array([[0.1], [-0.2]])
    dw, db = model.gradients(X, y)
    numeric = np.zeros_like(model.weights)
    eps = 1e-6
    for i in range(model.weights.shape[0]):
        model.weights[i, 0] += eps
        plus = model.loss(y, model.forward(X))
        model.weights[i, 0] -= 2*eps
        minus = model.loss(y, model.forward(X))
        model.weights[i, 0] += eps
        numeric[i, 0] = (plus-minus)/(2*eps)
    assert _relative_error(dw, numeric) < 1e-6
    model.bias += eps
    plus = model.loss(y, model.forward(X))
    model.bias -= 2*eps
    minus = model.loss(y, model.forward(X))
    model.bias += eps
    assert abs(db-(plus-minus)/(2*eps)) < 1e-6


def test_mlp_gradient_check():
    X = np.array([[0.2, -0.4], [1.0, 0.3], [-0.5, 0.8]])
    y = np.array([0, 1, 1])
    model = MLP(layer_sizes=(2, 3, 2, 1), l2=0.02, random_state=3)
    model.initialize_parameters()
    model.parameters["W1"][:] = np.array([[0.4, 0.3, 0.2], [0.2, 0.5, 0.4]])
    model.parameters["b1"][:] = 1.0
    model.parameters["W2"][:] = 0.2
    model.parameters["b2"][:] = 1.0
    model.parameters["W3"][:] = 0.3
    model.parameters["b3"][:] = 0.1
    grads = model.compute_gradients(X, y)
    eps = 1e-6
    for key in ("W1", "b1", "W2", "b2", "W3", "b3"):
        param = model.parameters[key]
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            param[idx] += eps
            plus = model.loss(y, model.forward(X))
            param[idx] -= 2*eps
            minus = model.loss(y, model.forward(X))
            param[idx] += eps
            numeric[idx] = (plus-minus)/(2*eps)
        assert _relative_error(grads[key], numeric) < 1e-6, key

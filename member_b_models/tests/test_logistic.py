import numpy as np
from member_b_models.models.logistic_regression import LogisticRegression


def test_logistic_tiny_batch_overfit():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression(learning_rate=0.1, epochs=1500, l2=0.0)
    model.fit(X, y)
    assert np.array_equal(model.predict(X), y)


def test_logistic_save_load_parity(tmp_path):
    X = np.array([[-1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1])
    model = LogisticRegression(epochs=20).fit(X, y)
    path = tmp_path/"logistic.npz"
    model.save(path)
    loaded = LogisticRegression.load(path)
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))


def test_logistic_seeded_determinism():
    X = np.array([[-1.0], [1.0]])
    y = np.array([0, 1])
    a = LogisticRegression(epochs=25).fit(X, y)
    b = LogisticRegression(epochs=25).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))

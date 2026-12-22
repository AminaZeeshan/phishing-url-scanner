import numpy as np
from member_b_models.models.neural_network import MLP


def test_mlp_tiny_batch_overfit():
    X = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    model = MLP(layer_sizes=(2, 64, 32, 1), learning_rate=0.01,
                epochs=250, batch_size=4, l2=0.0, patience=250, random_state=7)
    model.fit(X, y)
    assert np.mean((model.predict_proba(X) >= 0.5) == y) == 1.0


def test_mlp_save_load_parity(tmp_path):
    X = np.array([[-1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1])
    model = MLP(layer_sizes=(2, 64, 32, 1), epochs=2, batch_size=2).fit(X, y)
    path = tmp_path/"mlp.npz"
    model.save(path)
    loaded = MLP.load(path)
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))


def test_mlp_seeded_determinism():
    X = np.array([[-1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1])
    a = MLP(layer_sizes=(2, 64, 32, 1), epochs=3, batch_size=2, random_state=11).fit(X, y)
    b = MLP(layer_sizes=(2, 64, 32, 1), epochs=3, batch_size=2, random_state=11).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))

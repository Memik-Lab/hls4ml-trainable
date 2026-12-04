"""HAR-ORACLE: Keras is the oracle. These tests check the oracle itself against independent numpy arithmetic."""

import keras
import numpy as np
import pytest
import trainable_oracle as oracle


def _dense_model(n_in=4, n_out=3, activation=None, seed=1):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((n_in,))
    return keras.Model(inp, keras.layers.Dense(n_out, activation=activation, name='dense')(inp))


def _data(n=8, n_in=4, n_out=3, seed=2):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n_in)).astype('float32'), rng.normal(size=(n, n_out)).astype('float32')


def test_the_sum_form_mse_is_n_out_times_keras_mse():
    y = np.array([[1.0, 2.0, 3.0]], dtype='float32')
    p = np.array([[0.0, 0.0, 0.0]], dtype='float32')
    assert float(np.asarray(oracle.loss_function('mse')(y, p)).sum()) == pytest.approx(14.0)
    assert float(np.asarray(keras.losses.mean_squared_error(y, p)).sum()) == pytest.approx(14.0 / 3)


def test_one_sgd_step_matches_numpy():
    model = _dense_model()
    x, y = _data()
    w0, b0 = (w.copy() for w in model.layers[-1].get_weights())
    lr = 0.125
    got = oracle.train(
        model, x, y, order=[list(range(8))], batch_size=8, optimizer={'name': 'SGD', 'learning_rate': lr}, loss='mse'
    )
    grad_out = 2 * (x @ w0 + b0 - y)
    assert got['dense']['kernel'] == pytest.approx(w0 - lr * x.T @ grad_out / 8, abs=1e-5)
    assert got['dense']['bias'] == pytest.approx(b0 - lr * grad_out.mean(axis=0), abs=1e-5)


def test_three_adam_steps_match_keras_formula_in_numpy():
    model = _dense_model()
    x, y = _data()
    w, b = (v.copy().astype('float64') for v in model.layers[-1].get_weights())
    cfg = {'name': 'Adam', 'learning_rate': 0.01, 'beta_1': 0.9, 'beta_2': 0.99, 'epsilon': 1e-3}
    batches = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 4, 6]]
    got = oracle.train(model, x, y, order=batches, batch_size=4, optimizer=cfg, loss='mse')
    state = {name: [np.zeros_like(p), np.zeros_like(p)] for name, p in (('w', w), ('b', b))}
    for t, idx in enumerate(batches, start=1):
        grad_out = 2 * (x[idx] @ w + b - y[idx])
        grads = {'w': x[idx].T @ grad_out / 4, 'b': grad_out.mean(axis=0)}
        alpha = cfg['learning_rate'] * np.sqrt(1 - cfg['beta_2'] ** t) / (1 - cfg['beta_1'] ** t)
        params = {'w': w, 'b': b}
        for name in params:
            m, v = state[name]
            m += (grads[name] - m) * (1 - cfg['beta_1'])
            v += (grads[name] ** 2 - v) * (1 - cfg['beta_2'])
            params[name] -= m * alpha / (np.sqrt(v) + cfg['epsilon'])
    assert got['dense']['kernel'] == pytest.approx(w, abs=2e-5)
    assert got['dense']['bias'] == pytest.approx(b, abs=2e-5)


def test_softmax_cross_entropy_gradient_is_p_minus_y():
    model = _dense_model(activation='softmax')
    x, _ = _data()
    labels = np.eye(3, dtype='float32')[np.arange(8) % 3]
    w0, b0 = (w.copy() for w in model.layers[-1].get_weights())
    got = oracle.train(
        model,
        x,
        labels,
        order=[list(range(8))],
        batch_size=8,
        optimizer={'name': 'SGD', 'learning_rate': 0.5},
        loss='categorical_crossentropy',
    )
    logits = x @ w0 + b0
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert got['dense']['kernel'] == pytest.approx(w0 - 0.5 * x.T @ (p - labels) / 8, abs=1e-5)


def test_the_model_given_is_not_modified_and_the_order_is_followed():
    model = _dense_model()
    x, y = _data()
    before = [w.copy() for w in model.layers[-1].get_weights()]
    opt = {'name': 'SGD', 'learning_rate': 0.1}
    a = oracle.train(model, x, y, order=[[0, 1], [2, 3]], batch_size=2, optimizer=opt, loss='mse')
    b = oracle.train(model, x, y, order=[[2, 3], [0, 1]], batch_size=2, optimizer=opt, loss='mse')
    assert all(np.array_equal(w0, w1) for w0, w1 in zip(before, model.layers[-1].get_weights()))
    assert not np.allclose(a['dense']['kernel'], b['dense']['kernel'])


def test_epochs_give_the_weights_after_each_one():
    model = _dense_model()
    x, y = _data()
    history = oracle.train_epochs(
        model,
        x,
        y,
        orders=[[[0, 1, 2, 3]], [[4, 5, 6, 7]]],
        batch_size=4,
        optimizer={'name': 'SGD', 'learning_rate': 0.1},
        loss='mse',
    )
    assert len(history) == 2
    assert not np.allclose(history[0]['dense']['kernel'], history[1]['dense']['kernel'])


@pytest.mark.parametrize('tier, ok, bad', [('wide', 5e-5, 2e-4), ('narrow', 1e-2, 5e-2), ('table', 4e-2, 8e-2)])
def test_tolerance_tiers_are_relative_to_the_size_of_the_update(tier, ok, bad):
    start = np.zeros((2, 2))
    want = np.array([[1.0, -0.5], [0.25, 0.0]])
    oracle.assert_close({'l': {'kernel': want * (1 + ok)}}, {'l': {'kernel': want}}, {'l': {'kernel': start}}, tier=tier)
    with pytest.raises(AssertionError, match='kernel'):
        oracle.assert_close(
            {'l': {'kernel': want * (1 + bad)}}, {'l': {'kernel': want}}, {'l': {'kernel': start}}, tier=tier
        )


def test_an_unknown_tier_is_an_error():
    with pytest.raises(ValueError, match='tier'):
        oracle.assert_close({}, {}, {}, tier='loose')

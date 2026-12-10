"""Small exact models where every posterior can be checked independently."""

from itertools import product

import numpy as np
import pytest

from ml.models import BayesianNetwork


def _chain():
    return BayesianNetwork(nodes=["a", "b", "c"], edges=[("a", "b"), ("b", "c")]).set_cpts({
        "a": [0.7, 0.3],
        "b": [[0.9, 0.1], [0.2, 0.8]],
        "c": [[0.8, 0.2], [0.1, 0.9]],
    })


def test_graph_and_cpt_validation():
    with pytest.raises(ValueError, match="acyclic"):
        BayesianNetwork([0, 1], [(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="unknown"):
        BayesianNetwork([0, 1], [(2, 1)])
    with pytest.raises(ValueError, match="shape"):
        BayesianNetwork([0, 1], [(0, 1)]).set_cpts({0: [0.5, 0.5], 1: [0.5, 0.5]})
    with pytest.raises(ValueError, match="probability"):
        BayesianNetwork([0]).set_cpts({0: [0.4, 0.4]})


def test_fit_laplace_and_parent_order():
    x = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0]])
    model = BayesianNetwork(smoothing=1).fit(x, parents={0: [], 1: [0], 2: [1, 0]})
    np.testing.assert_allclose(model.cpts[0], [0.5, 0.5])
    np.testing.assert_allclose(model.cpts[1], [[0.75, 0.25], [0.25, 0.75]])
    np.testing.assert_allclose(model.cpts[2][0, 0], [0.5, 0.5])
    assert model.cpts[2].shape == (2, 2, 2)
    with pytest.raises(ValueError, match="unobserved"):
        BayesianNetwork(smoothing=0).fit(x, parents={0: [], 1: [], 2: [0, 1]})
    with pytest.raises(ValueError, match="integer"):
        BayesianNetwork(nodes=[0, 1]).fit([[0.5, 1]])


def test_fit_without_nodes_or_parents_and_invalid_data_preserves_graph():
    model = BayesianNetwork()
    with pytest.raises(ValueError, match="integer"):
        model.fit([[0.5, 1]])
    assert model.nodes == [] and model.parents == {} and model.order == []
    with pytest.raises(ValueError, match="nonempty"):
        model.fit(np.empty((0, 2)))
    assert model.nodes == []
    x = np.array([[0, 1], [1, 0], [1, 1]])
    assert model.fit(x) is model
    assert model.nodes == [0, 1] and model.parents == {0: [], 1: []}
    assert model.order == [0, 1]
    np.testing.assert_allclose(model.cpts[0], [0.4, 0.6])
    np.testing.assert_allclose(model.cpts[1], [0.4, 0.6])
    np.testing.assert_allclose(model.query([0]), model.cpts[0])


def test_variable_elimination_matches_enumeration():
    model = _chain()
    for query_vars, evidence in [
        (["a"], {"c": 1}),
        (["c", "a"], {"b": 0}),
        (["b"], {}),
        (["a", "c"], {"a": 1}),
        (["a", "c"], {"a": 1, "c": 0}),
        (["a", "b", "c"], {"a": 1, "c": 0}),
        (["c", "b", "a"], {"c": 0, "a": 1, "b": 1}),
    ]:
        expected = np.zeros(tuple(model.cardinalities[v] for v in query_vars))
        for a, b, c in product(range(2), repeat=3):
            state = {"a": a, "b": b, "c": c}
            if all(state[key] == value for key, value in evidence.items()):
                expected[tuple(state[key] for key in query_vars)] += model.cpts["a"][a] * model.cpts["b"][a, b] * model.cpts["c"][b, c]
        expected /= expected.sum()
        np.testing.assert_allclose(model.query(query_vars, evidence), expected)
    with pytest.raises(ValueError, match="zero probability"):
        BayesianNetwork([0]).set_cpts({0: [1, 0]}).query([0], {0: 1})


def test_predict_proba_accepts_evidence_only_and_ignores_unobserved_columns():
    model = _chain()
    evidence_only = np.array([[0], [1]])
    expected = np.array([model.query(["a"], {"c": state}) for state in evidence_only[:, 0]])
    np.testing.assert_allclose(model.predict_proba(evidence_only, "a", ["c"]), expected)
    full = np.array([[-1, -1, 0], [99, 99, 1]])
    np.testing.assert_allclose(model.predict_proba(full, "a", ["c"]), expected)
    with pytest.raises(ValueError, match="cardinality"):
        model.predict_proba(np.array([[2]]), "a", ["c"])
    with pytest.raises(ValueError, match="integer"):
        model.predict_proba(np.array([[0.5]]), "a", ["c"])


def test_prediction_score_and_conditional_sampling():
    model = _chain()
    x = np.array([[0, 0, 0], [1, 0, 1]])
    probs = model.predict_proba(x, target="a", evidence_vars=["c"])
    np.testing.assert_allclose(probs[0], model.query(["a"], {"c": 0}))
    np.testing.assert_array_equal(model.predict(x, "a", ["c"]), probs.argmax(axis=1))
    expected = np.log(0.7 * 0.9 * 0.8) + np.log(0.3 * 0.2 * 0.2)
    assert model.score(x) == pytest.approx(expected)
    assert model.score(x, mean=True) == pytest.approx(expected / 2)
    samples = model.sample(4000, evidence={"c": 1}, random_state=123)
    assert samples.shape == (4000, 3)
    assert np.all(samples[:, 2] == 1)
    assert samples[:, 0].mean() == pytest.approx(model.query(["a"], {"c": 1})[1], abs=0.04)
    np.testing.assert_array_equal(samples, model.sample(4000, evidence={"c": 1}, random_state=123))

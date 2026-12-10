"""Discrete Bayesian networks with tabular CPTs and exact variable elimination."""

from collections.abc import Mapping, Sequence

import numpy as np


class BayesianNetwork:
    """A DAG of finite, zero-based integer variables.

    CPT axes are ordered by the node's parents (in edge order), then by the node.
    ``query`` returns an array whose axes follow ``query_vars``. Exact inference
    is exponential in the graph's induced width.
    """

    def __init__(self, nodes: Sequence | None = None, edges: Sequence[tuple] = (), smoothing: float = 1.0, random_state=None):
        if not np.isfinite(smoothing) or smoothing < 0:
            raise ValueError("smoothing must be finite and nonnegative")
        self.nodes = list(nodes) if nodes is not None else []
        self.edges = list(edges)
        self.smoothing = smoothing
        self.random_state = random_state
        self.parents = {}
        self.order = []
        self.cardinalities = {}
        self.cpts = {}
        self._validate_graph()

    def _validate_graph(self):
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("nodes must be unique")
        parents = {node: [] for node in self.nodes}
        children = {node: [] for node in self.nodes}
        for parent, child in self.edges:
            if parent not in parents or child not in parents:
                raise ValueError("edge references an unknown node")
            if parent in parents[child]:
                raise ValueError("duplicate edge")
            parents[child].append(parent)
            children[parent].append(child)
        pending = {node: len(parents[node]) for node in self.nodes}
        queue = [node for node in self.nodes if pending[node] == 0]
        order = []
        for node in queue:
            order.append(node)
            for child in children[node]:
                pending[child] -= 1
                if pending[child] == 0:
                    queue.append(child)
        if len(order) != len(self.nodes):
            raise ValueError("Bayesian network must be acyclic")
        self.parents, self.order = parents, order

    def set_cpts(self, cpts: Mapping) -> "BayesianNetwork":
        """Set complete conditional tables; each parent configuration sums to one."""
        if set(cpts) != set(self.nodes):
            raise ValueError("provide exactly one CPT for each node")
        tables = {node: np.asarray(cpts[node], dtype=float).copy() for node in self.nodes}
        cards = {node: table.shape[-1] for node, table in tables.items() if table.ndim and table.shape[-1] > 0}
        if len(cards) != len(self.nodes):
            raise ValueError("CPTs must have a nonempty final axis")
        for node, table in tables.items():
            shape = tuple(cards[parent] for parent in self.parents[node]) + (cards[node],)
            if table.shape != shape:
                raise ValueError(f"CPT for {node!r} must have shape {shape}")
            if not np.all(np.isfinite(table)) or np.any(table < 0) or not np.allclose(table.sum(axis=-1), 1):
                raise ValueError(f"CPT for {node!r} is not a probability distribution")
        self.cpts, self.cardinalities = tables, cards
        return self

    def _validate_data(self, X, *, fitted=False, columns=None):
        raw = np.asarray(X)
        columns = self.nodes if columns is None else columns
        if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != len(columns):
            raise ValueError("X must be a nonempty matrix with one column per node")
        if not np.issubdtype(raw.dtype, np.number) or not np.all(np.isfinite(raw)) or np.any(raw < 0) or np.any(raw != np.floor(raw)):
            raise ValueError("X must contain nonnegative integer states")
        X = raw.astype(np.int64)
        if fitted and any(np.any(X[:, j] >= self.cardinalities[node]) for j, node in enumerate(columns)):
            raise ValueError("state outside the learned cardinality")
        return X

    def fit(self, X, parents: Mapping | None = None) -> "BayesianNetwork":
        """Estimate every CPT by frequency with additive Laplace smoothing.

        Columns correspond to ``nodes`` (or 0..n-1 when nodes are omitted).
        Unobserved states must be declared with manual CPTs instead.
        """
        raw = np.asarray(X)
        if not self.nodes:
            if raw.ndim != 2 or raw.shape[1] == 0:
                raise ValueError("X must be a nonempty matrix with one column per node")
            X = self._validate_data(raw, columns=range(raw.shape[1]))
            self.nodes = list(range(X.shape[1]))
            self._validate_graph()
        else:
            X = self._validate_data(raw)
        if parents is not None:
            if set(parents) != set(self.nodes):
                raise ValueError("parents must specify every node")
            self.edges = [(p, node) for node in self.nodes for p in parents[node]]
            self._validate_graph()
        cards = {node: int(X[:, j].max()) + 1 for j, node in enumerate(self.nodes)}
        idx = {node: j for j, node in enumerate(self.nodes)}
        tables = {}
        for node in self.nodes:
            axes = [*self.parents[node], node]
            counts = np.zeros(tuple(cards[p] for p in axes), dtype=float)
            np.add.at(counts, tuple(X[:, idx[p]] for p in axes), 1)
            counts += self.smoothing
            totals = counts.sum(axis=-1, keepdims=True)
            if np.any(totals == 0):
                raise ValueError("unobserved parent configuration requires positive smoothing")
            tables[node] = counts / totals
        return self.set_cpts(tables)

    def _check_ready(self):
        if set(self.cpts) != set(self.nodes) or not self.nodes:
            raise ValueError("set CPTs or fit the network before use")

    def _validate_evidence(self, evidence):
        evidence = dict(evidence or {})
        for node, state in evidence.items():
            if node not in self.cardinalities or not isinstance(state, (int, np.integer)) or not 0 <= state < self.cardinalities[node]:
                raise ValueError(f"invalid evidence for {node!r}")
        return evidence

    @staticmethod
    def _multiply(factors):
        scope = list(dict.fromkeys(v for axes, _ in factors for v in axes))
        result = np.ones(())
        for axes, values in factors:
            aligned = [scope.index(v) for v in axes]
            shape = [1] * len(scope)
            for i, axis in enumerate(aligned):
                shape[axis] = values.shape[i]
            result = result * values.reshape(shape)
        return scope, result

    def query(self, query_vars: Sequence, evidence: Mapping | None = None) -> np.ndarray:
        """Return P(query_vars | evidence) via sum-product variable elimination."""
        self._check_ready()
        variables = list(query_vars)
        if not variables or len(set(variables)) != len(variables) or any(v not in self.nodes for v in variables):
            raise ValueError("query_vars must be distinct known nodes")
        evidence = self._validate_evidence(evidence)
        factors = []
        for node in self.nodes:
            axes = [*self.parents[node], node]
            slices = tuple(evidence.get(v, slice(None)) for v in axes)
            factors.append(([v for v in axes if v not in evidence], self.cpts[node][slices]))
        for variable in self.order:
            if variable in variables or variable in evidence:
                continue
            related = [f for f in factors if variable in f[0]]
            factors = [f for f in factors if variable not in f[0]]
            axes, product = self._multiply(related)
            factors.append(([v for v in axes if v != variable], product.sum(axis=axes.index(variable))))
        axes, values = self._multiply(factors)
        free = [v for v in variables if v not in evidence]
        if free:
            values = values.transpose([axes.index(v) for v in free])
        for i, node in enumerate(variables):
            if node in evidence:
                values = np.expand_dims(values, i)
                values = values * (np.arange(self.cardinalities[node]) == evidence[node]).reshape(
                    (1,) * i + (self.cardinalities[node],) + (1,) * (values.ndim - i - 1)
                )
        total = values.sum()
        if total <= 0:
            raise ValueError("evidence has zero probability")
        return values / total

    def predict_proba(self, X, target, evidence_vars: Sequence) -> np.ndarray:
        self._check_ready()
        evidence_vars = list(evidence_vars)
        if target not in self.nodes or target in evidence_vars or len(set(evidence_vars)) != len(evidence_vars) or any(v not in self.nodes for v in evidence_vars):
            raise ValueError("invalid target or evidence_vars")
        raw = np.asarray(X)
        if raw.ndim != 2 or raw.shape[1] not in (len(self.nodes), len(evidence_vars)):
            raise ValueError("X must have one column per node or per evidence variable")
        if raw.shape[1] == len(self.nodes):
            idx = {node: j for j, node in enumerate(self.nodes)}
            raw = raw[:, [idx[v] for v in evidence_vars]]
        X = self._validate_data(raw, fitted=True, columns=evidence_vars)
        return np.array([self.query([target], dict(zip(evidence_vars, map(int, row)))) for row in X])

    def predict(self, X, target, evidence_vars: Sequence) -> np.ndarray:
        return self.predict_proba(X, target, evidence_vars).argmax(axis=1)

    def score(self, X, mean: bool = False) -> float:
        """Return joint log-likelihood, summed over rows (mean if requested)."""
        self._check_ready()
        X = self._validate_data(X, fitted=True)
        idx = {node: j for j, node in enumerate(self.nodes)}
        log_probs = np.zeros(len(X))
        with np.errstate(divide="ignore"):
            for node in self.nodes:
                log_probs += np.log(self.cpts[node][tuple(X[:, idx[v]] for v in (*self.parents[node], node))])
        return float(log_probs.mean() if mean else log_probs.sum())

    def sample(self, n: int, evidence: Mapping | None = None, random_state=None) -> np.ndarray:
        """Draw exact conditional samples, retaining columns in ``nodes`` order."""
        self._check_ready()
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        evidence = self._validate_evidence(evidence)
        rng = np.random.default_rng(self.random_state if random_state is None else random_state)
        samples = np.empty((n, len(self.nodes)), dtype=int)
        idx = {node: j for j, node in enumerate(self.nodes)}
        for row in samples:
            observed = evidence.copy()
            for node in self.order:
                if node not in observed:
                    probabilities = self.query([node], observed)
                    observed[node] = int(rng.choice(self.cardinalities[node], p=probabilities))
                row[idx[node]] = observed[node]
        return samples

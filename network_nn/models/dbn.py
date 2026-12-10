"""Bernoulli RBMs and a greedily pretrained deep belief network."""

from collections.abc import Sequence

import numpy as np

from network_nn.autograd import functional as F
from network_nn.nn.layers import Linear
from network_nn.nn.module import Module, ModuleList
from network_nn.optim import Adam
from network_nn.tensor import Parameter, Tensor, no_grad


def _positive_integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value > 0


def _nonnegative_integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _as_batch(x, width, *, binary=False):
    values = x.data if isinstance(x, Tensor) else np.asarray(x)
    if values.ndim != 2 or values.shape[1] != width or values.shape[0] == 0:
        raise ValueError(f"input must have shape (n, {width}) with n > 0")
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("inputs must contain probabilities in [0, 1]")
    if binary and np.any((values != 0) & (values != 1)):
        raise ValueError("RBM training expects binary observations")
    return x if isinstance(x, Tensor) else Tensor(values.astype(float))


class RBM(Module):
    """Bernoulli-visible / Bernoulli-hidden restricted Boltzmann machine.

    CD-k is an unsupervised in-place parameter update, not an autograd step.
    ``forward`` and ``reconstruct`` return probabilities; ``sample_h/v``
    return binary samples. Visible data for CD-k must be binary.
    """

    def __init__(self, visible_dim: int, hidden_dim: int, rng=None):
        super().__init__()
        if visible_dim <= 0 or hidden_dim <= 0:
            raise ValueError("layer dimensions must be positive")
        self.visible_dim, self.hidden_dim = visible_dim, hidden_dim
        self.rng = rng if rng is not None else np.random.default_rng()
        self.weight = Parameter(self.rng.normal(0, 0.01, (visible_dim, hidden_dim)))
        self.visible_bias = Parameter(np.zeros(visible_dim))
        self.hidden_bias = Parameter(np.zeros(hidden_dim))

    def forward(self, v: Tensor) -> Tensor:
        return F.sigmoid(v @ self.weight + self.hidden_bias)

    def visible_prob(self, h: Tensor) -> Tensor:
        return F.sigmoid(h @ self.weight.T + self.visible_bias)

    def sample_h(self, v: Tensor) -> Tensor:
        with no_grad():
            p = self.forward(v).data
            return Tensor((self.rng.random(p.shape) < p).astype(float))

    def sample_v(self, h: Tensor) -> Tensor:
        with no_grad():
            p = self.visible_prob(h).data
            return Tensor((self.rng.random(p.shape) < p).astype(float))

    def free_energy(self, v: Tensor) -> Tensor:
        """Free energy per row (monitoring only; no gradient graph)."""
        v = _as_batch(v, self.visible_dim)
        activation = v.data @ self.weight.data + self.hidden_bias.data
        return Tensor(-v.data @ self.visible_bias.data - np.logaddexp(0, activation).sum(axis=1))

    def contrastive_divergence(self, v: Tensor, k: int = 1, lr: float = 0.1) -> float:
        """Perform one CD-k update and return pre-update reconstruction BCE."""
        v = _as_batch(v, self.visible_dim, binary=True)
        if not _positive_integer(k) or not np.isfinite(lr) or lr <= 0:
            raise ValueError("k and lr must be positive")
        with no_grad():
            positive_h = self.forward(v).data
            negative_v = v
            for _ in range(k):
                sampled_h = self.sample_h(negative_v)
                negative_v = self.sample_v(sampled_h)
            negative_h = self.forward(negative_v).data
            recon = self.reconstruct(v)
            loss = F.binary_cross_entropy(recon, v).item()
            batch = v.shape[0]
            self.weight.data += lr * (v.data.T @ positive_h - negative_v.data.T @ negative_h) / batch
            self.visible_bias.data += lr * (v.data - negative_v.data).mean(axis=0)
            self.hidden_bias.data += lr * (positive_h - negative_h).mean(axis=0)
        return float(loss)

    def reconstruct(self, v: Tensor) -> Tensor:
        return self.visible_prob(self.forward(v))


class DBN(Module):
    """Stack of RBMs; encode uses mean-field probabilities for stable features.

    ``pretrain`` greedily fits each layer via CD-k. ``fine_tune`` optionally
    attaches a classifier and optimizes the entire stack with backpropagation.
    """

    def __init__(self, visible_dim: int, hidden_layers: Sequence[int], num_classes: int | None = None, rng=None):
        super().__init__()
        if visible_dim <= 0 or not hidden_layers or any(width <= 0 for width in hidden_layers):
            raise ValueError("visible_dim and hidden layer widths must be positive")
        if num_classes is not None and num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.visible_dim = visible_dim
        self.hidden_layers = tuple(hidden_layers)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.rbms = ModuleList(RBM(a, b, rng=self.rng) for a, b in zip((visible_dim, *hidden_layers[:-1]), hidden_layers))
        self.classifier = Linear(hidden_layers[-1], num_classes) if num_classes is not None else None

    def encode(self, x: Tensor) -> Tensor:
        h = x
        for rbm in self.rbms:
            h = rbm(h)
        return h

    transform = encode

    def forward(self, x: Tensor) -> Tensor:
        h = self.encode(x)
        return self.classifier(h) if self.classifier is not None else h

    def reconstruct(self, x: Tensor) -> Tensor:
        h = self.encode(x)
        for rbm in reversed(list(self.rbms)):
            h = rbm.visible_prob(h)
        return h

    def pretrain(self, x: Tensor, epochs: int = 10, batch_size: int = 32, lr: float = 0.1, k: int = 1) -> list[list[float]]:
        """Return per-layer lists of epoch-average reconstruction BCEs."""
        x = _as_batch(x, self.visible_dim, binary=True)
        if not _positive_integer(epochs) or not _positive_integer(batch_size):
            raise ValueError("epochs and batch_size must be positive integers")
        history = []
        with no_grad():
            for rbm in self.rbms:
                # Each upper RBM models binary hidden *samples*, not probabilities.
                layer_data = x.data.copy()
                layer_history = []
                for _ in range(epochs):
                    indices = self.rng.permutation(len(layer_data))
                    losses = []
                    for start in range(0, len(indices), batch_size):
                        batch = Tensor(layer_data[indices[start:start + batch_size]])
                        losses.append(rbm.contrastive_divergence(batch, k=k, lr=lr))
                    layer_history.append(float(np.mean(losses)))
                history.append(layer_history)
                x = rbm.sample_h(Tensor(layer_data))
        return history

    def sample(self, n: int, gibbs_steps: int = 100) -> Tensor:
        """Gibbs sample from the top RBM, then sample down the lower layers."""
        if not _nonnegative_integer(n) or not _positive_integer(gibbs_steps):
            raise ValueError("n must be nonnegative and gibbs_steps positive")
        top = self.rbms[-1]
        with no_grad():
            v = Tensor((self.rng.random((n, top.visible_dim)) < 0.5).astype(float))
            for _ in range(gibbs_steps):
                v = top.sample_v(top.sample_h(v))
            for rbm in reversed(list(self.rbms)[:-1]):
                v = rbm.sample_v(v)
        return v

    def fine_tune(self, x: Tensor, y, epochs: int = 50, batch_size: int = 32, lr: float = 0.01) -> list[float]:
        """Train an attached softmax classifier and the pretrained RBM weights."""
        x = _as_batch(x, self.visible_dim)
        y = np.asarray(y)
        if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0):
            raise ValueError("y must contain one nonnegative integer class per row")
        if not _positive_integer(epochs) or not _positive_integer(batch_size) or not np.isfinite(lr) or lr <= 0:
            raise ValueError("epochs, batch_size, and lr must be positive")
        if self.classifier is None:
            self.classifier = Linear(self.hidden_layers[-1], int(y.max()) + 1)
        if np.any(y >= self.classifier.out_features):
            raise ValueError("y contains a class outside the classifier")
        optimizer = Adam(self.parameters(), lr=lr)
        history = []
        self.train()
        for _ in range(epochs):
            losses = []
            indices = self.rng.permutation(len(x))
            for start in range(0, len(indices), batch_size):
                batch = indices[start:start + batch_size]
                optimizer.zero_grad()
                loss = F.cross_entropy(self(Tensor(x.data[batch])), Tensor(y[batch]))
                loss.backward()
                optimizer.step()
                losses.append(float(loss.data))
            history.append(float(np.mean(losses)))
        return history

    def predict(self, x: Tensor) -> np.ndarray:
        if self.classifier is None:
            raise ValueError("fine_tune or supply num_classes before predicting")
        with no_grad():
            return self(x).data.argmax(axis=1)

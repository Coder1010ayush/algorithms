import numpy as np
import pytest

from network_nn import Tensor, models, nn, optim


def _train(model, loss_fn, x, steps, lr=1e-2):
    opt = optim.Adam(model.parameters(), lr=lr)
    first = None
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(x)
        loss.backward()
        opt.step()
        first = float(loss.data) if first is None else first
    return first, float(loss.data)


def test_autoencoder_compresses_low_rank_data(rng):
    nn.init.seed(0)
    basis = rng.standard_normal((3, 20))
    x = Tensor(rng.standard_normal((128, 3)) @ basis)
    ae = models.Autoencoder(20, hidden=(16, 3))
    first, last = _train(ae, ae.reconstruction_loss, x, steps=300)
    assert ae.encode(x).shape == (128, 3)
    assert last < first * 0.1


def test_vae_trains_and_samples(rng):
    nn.init.seed(0)
    x = Tensor((rng.random((96, 12)) > 0.5).astype(float))
    vae = models.VariationalAutoencoder(12, hidden=(24,), latent_dim=4, rng=rng)

    def loss_fn(batch):
        recon, mu, log_var = vae(batch)
        return models.vae_loss(recon, batch, mu, log_var, reconstruction="bce")

    first, last = _train(vae, loss_fn, x, steps=150)
    assert last < first
    vae.eval()
    recon, mu, _ = vae(x)
    assert recon.shape == x.shape and mu.shape == (96, 4)
    assert np.all((recon.data >= 0) & (recon.data <= 1))
    assert vae.sample(5).shape == (5, 12)


def test_gan_learns_a_shifted_gaussian(rng):
    nn.init.seed(0)
    real_np = rng.normal(loc=4.0, scale=0.5, size=(256, 1))
    gan = models.GAN(data_dim=1, latent_dim=4, generator_hidden=(16,), discriminator_hidden=(16,), rng=rng)
    opt_g = optim.Adam(gan.generator.parameters(), lr=5e-3)
    opt_d = optim.Adam(gan.discriminator.parameters(), lr=5e-3)
    assert abs(gan.sample(256).data.mean() - 4.0) > 1.5
    for _ in range(300):
        stats = gan.train_step(Tensor(real_np), opt_g, opt_d)
    assert np.isfinite(stats["d_loss"]) and np.isfinite(stats["g_loss"])
    samples = gan.sample(512).data
    assert abs(samples.mean() - 4.0) < 1.0
    assert 0.2 < samples.std() < 1.5
    assert abs(stats["d_loss"] - 2 * np.log(2)) < 0.4  # discriminator near the 50/50 equilibrium
    assert gan.sample(7).shape == (7, 1)


def test_rbm_cd_reconstruction_and_free_energy(rng):
    nn.init.seed(1)
    x = Tensor(np.tile(np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]]), (100, 1)))
    rbm = models.RBM(4, 2, rng=np.random.default_rng(1))
    assert rbm.free_energy(x).shape == (200,)
    initial = float(np.mean((rbm.reconstruct(x).data - x.data) ** 2))
    for _ in range(600):
        loss = rbm.contrastive_divergence(x, k=1, lr=0.1)
    final = float(np.mean((rbm.reconstruct(x).data - x.data) ** 2))
    assert np.isfinite(loss) and final < initial * 0.4
    assert len(list(rbm.parameters())) == 3
    assert set(np.unique(rbm.sample_h(x).data)).issubset({0, 1})
    with pytest.raises(ValueError, match="binary"):
        rbm.contrastive_divergence(Tensor(np.full((2, 4), 0.5)))


def test_dbn_pretrain_generative_sampling_and_fine_tuning(rng):
    nn.init.seed(3)
    x_np = np.tile(np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]]), (48, 1))
    x = Tensor(x_np)
    y = np.tile([0, 1], 48)
    dbn = models.DBN(4, (5, 3), num_classes=2, rng=np.random.default_rng(3))
    history = dbn.pretrain(x, epochs=25, batch_size=16, lr=0.1, k=1)
    assert len(history) == 2 and all(len(layer) == 25 for layer in history)
    assert all(np.isfinite(layer).all() and np.mean(layer[-5:]) < np.mean(layer[:5]) for layer in history)
    assert dbn.encode(x).shape == (96, 3)
    assert dbn.transform(x).shape == (96, 3)
    assert dbn.reconstruct(x).shape == (96, 4)
    sample = dbn.sample(11, gibbs_steps=15)
    assert sample.shape == (11, 4)
    assert set(np.unique(sample.data)).issubset({0, 1})
    assert len(list(dbn.parameters())) == 8
    losses = dbn.fine_tune(x, y, epochs=75, batch_size=24, lr=0.02)
    assert losses[-1] < losses[0] * 0.5
    assert np.mean(dbn.predict(x) == y) > 0.95
    dbn.eval()
    assert dbn(x).shape == (96, 2)


def test_dbn_pretrain_validates_binary_input_and_integer_arguments():
    x = Tensor(np.tile([[1., 0.], [0., 1.]], (3, 1)))
    dbn = models.DBN(2, (3,), rng=np.random.default_rng(4))
    with pytest.raises(ValueError, match="binary"):
        dbn.pretrain(Tensor(np.full((2, 2), 0.5)))
    assert len(dbn.pretrain(x, epochs=np.int64(1), batch_size=np.int64(2), k=np.int64(1))) == 1
    assert dbn.sample(np.int64(2), gibbs_steps=np.int64(2)).shape == (2, 2)
    for kwargs in ({"epochs": True}, {"batch_size": False}, {"k": True}):
        with pytest.raises(ValueError, match="positive"):
            dbn.pretrain(x, **kwargs)
    for kwargs in ({"n": True}, {"gibbs_steps": False}):
        with pytest.raises(ValueError):
            dbn.sample(n=kwargs.get("n", 1), gibbs_steps=kwargs.get("gibbs_steps", 1))
    with pytest.raises(ValueError, match="positive"):
        dbn.fine_tune(x, np.array([0, 1] * 3), epochs=True)

import pytest

from rl import format_report, run_benchmark
from rl.benchmark import main
from rl.utils import clip_grad_norm_
from network_nn.tensor import Parameter


def test_multi_seed_runner_and_cli(capsys):
    result = run_benchmark("q_learning", episodes=3, seeds=(0, 1), eval_episodes=2)
    assert [run.seed for run in result.runs] == [0, 1]
    assert all(len(run.evaluation.returns) == 2 for run in result.runs)
    assert result.aggregate["return"]["std"] >= 0
    assert "mean ± std" in format_report([result])
    main(["--algos", "sarsa", "--episodes", "2", "--seeds", "0", "--eval-episodes", "1"])
    assert "sarsa" in capsys.readouterr().out
    with pytest.raises(ValueError):
        run_benchmark("unknown")


def test_gradient_clipping():
    p = Parameter([0.0, 0.0]); p.grad = __import__("numpy").array([3., 4.])
    assert clip_grad_norm_([p], 1.0) == 5.0
    assert abs((p.grad ** 2).sum() - 1.0) < 1e-10

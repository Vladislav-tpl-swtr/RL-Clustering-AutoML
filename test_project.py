import unittest
from src.search import search, Environment
from src.models import build, evaluate
from src.data import load
import numpy as np
import math


class Tests(unittest.TestCase):
    def test_har(self):
        from src.har import pipeline

        X = np.random.default_rng(42).normal(size=(155, 561))
        for model, n in zip(
            ["kmeans", "dbscan", "hdbscan", "gmm"], [22272, 15360, 30720, 111360]
        ):
            axes, decode, predict = pipeline(model, X, True)
            self.assertEqual(math.prod(map(len, axes)), n)
            last = decode(tuple(len(a) - 1 for a in axes))
            self.assertEqual(last["dimensions"], 561)
            if model == "kmeans":
                self.assertEqual(last["n_clusters"], 30)
                self.assertEqual(predict(decode((0, 0, 0, 0, 1, 0))).shape, (155,))
            if model == "dbscan":
                self.assertNotEqual(
                    decode((0, 0, 0, 0, 0))["eps"], decode((0, 0, 0, 1, 0))["eps"]
                )

    def test_double_target(self):
        from src.search import DQN
        import torch

        # Онлайн-сеть выбирает первый выход, целевая предпочла бы второй.
        env = Environment([[0, 1, 2]])
        for double, expected in [(False, 3 * 0.95 - 0.5), (True, 0.5 * 0.95**2)]:
            agent = DQN(env, 42, double=double)
            with torch.no_grad():
                for net in [agent.net, agent.target]:
                    for w in net.parameters():
                        w.zero_()
                agent.net[-1].bias[0] = 1
                agent.target[-1].bias.copy_(torch.tensor([1.0, 3.0]))
            for _ in range(16):
                value = agent.learn((1,), 1, 0, (1,), [0, 1], False)
            self.assertAlmostEqual(value, expected, places=5)

    def test_sizes(self):
        X, _ = load("moons")
        for model, n in zip(
            ["kmeans", "dbscan", "hdbscan", "gmm"], [336, 480, 960, 1680]
        ):
            axes, _ = build(model, X)
            self.assertEqual(math.prod(map(len, axes)), n)

    def test_budget(self):
        for method in [
            "grid_search",
            "random_search",
            "optuna_tpe",
            "q_learning",
            "dqn",
            "double_dqn",
        ]:
            seen = []

            def score(s, log=None):
                seen.append(s)
                return sum(s) / 10

            search(method, [list(range(6)), list(range(5))], 25, 42, score)
            self.assertEqual(len(seen), 25)
            if method == "grid_search":
                self.assertEqual(len(set(seen)), 25)

    def test_actions(self):
        env = Environment([[1, 2], ["a", "b", "c"]])
        self.assertEqual(len(env.valid((0, 1))), 3)

    def test_noise(self):
        X = np.array([[0], [0], [1], [1], [9]])
        self.assertEqual(evaluate(X, np.array([0, 0, 1, 1, -1]))["score"], 0.8)
        self.assertEqual(evaluate(X, np.full(5, -1))["score"], -1)


class TransferTests(unittest.TestCase):
    def test_features(self):
        from src.transfer import synthetic, context, TransferEnv

        X = synthetic(9)
        np.testing.assert_array_equal(X, synthetic(9))
        axes, _ = build("dbscan", X)
        env = TransferEnv(axes)
        state = (0, 0, 0)
        self.assertEqual(
            len(env.encode(state)), len(env.encode(state + context(X) + (0.4,)))
        )
        self.assertEqual(env.encode(state + context(X) + (0.4,))[-1], 0.4)

    def test_warm_budget(self):
        points = []

        def score(state):
            points.append(state)
            return 0.5

        search(
            "optuna_tpe", [[0, 1], ["a", "b"]], 10, 42, score, initial=[(1, 1), (0, 1)]
        )
        self.assertEqual(len(points), 10)
        self.assertEqual(points[:2], [(1, 1), (0, 1)])

import unittest
from src.search import search, Environment
from src.models import build, evaluate
from src.data import load
import numpy as np
import math


class Tests(unittest.TestCase):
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

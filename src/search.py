"""Все стратегии получают только функцию оценки и дискретные оси."""

import random, itertools, copy
import numpy as np
from collections import defaultdict, deque


class Environment:
    def __init__(self, axes):
        self.axes = axes
        self.actions = []
        for i, v in enumerate(axes):
            categorical = isinstance(v[0], str)
            for x in range(len(v)) if categorical else [-1, 1]:
                self.actions.append((i, x, categorical))

    def move(self, state, a):
        i, x, cat = self.actions[a]
        return state[:i] + (x if cat else state[i] + x,) + state[i + 1 :]

    def valid(self, state):
        return [
            i
            for i, (j, x, c) in enumerate(self.actions)
            if (x != state[j] if c else 0 <= state[j] + x < len(self.axes[j]))
        ]

    def encode(self, state):
        out = []
        for j, v in zip(state, self.axes):
            if isinstance(v[0], str):
                out.extend(int(j == i) for i in range(len(v)))
            else:
                out.append(j / (len(v) - 1))
        return out


class QLearning:
    def __init__(self, env):
        self.q = defaultdict(lambda: np.zeros(len(env.actions)))

    def values(self, s):
        return self.q[s]

    def learn(self, s, a, r, t, allowed, done):
        target = r if done else r + 0.95 * max(self.q[t][allowed])
        self.q[s][a] += 0.1 * (target - self.q[s][a])


class DQN:
    def __init__(self, env, seed, double=False):
        self.double = double
        import torch
        from torch import nn

        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.env = env
        size = len(env.encode([0] * len(env.axes)))
        self.net = nn.Sequential(
            nn.Linear(size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, len(env.actions)),
        )
        self.target = copy.deepcopy(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.buffer = deque(maxlen=10000)
        self.rng = random.Random(seed)
        self.steps = 0

    def values(self, s):
        import torch

        with torch.no_grad():
            return self.net(torch.Tensor(self.env.encode(s))).numpy()

    def learn(self, s, a, r, t, allowed, done):
        import torch

        mask = [i in allowed for i in range(len(self.env.actions))]
        self.buffer.append(
            (self.env.encode(s), a, float(r), self.env.encode(t), mask, done)
        )
        if len(self.buffer) < 16:
            return
        x, act, reward, y, valid, end = zip(*self.rng.sample(list(self.buffer), 16))
        pred = self.net(torch.Tensor(x))[range(16), list(act)]
        with torch.no_grad():
            next_states = torch.Tensor(y)
            estimates = self.target(next_states)
            # Double DQN выбирает допустимое действие онлайн-сетью.
            selector = self.net(next_states) if self.double else estimates
            indices = selector.masked_fill(~torch.tensor(valid), -torch.inf).argmax(
                1, keepdim=True
            )
            future = estimates.gather(1, indices).squeeze(1)
            target = torch.Tensor(reward) + 0.95 * future.masked_fill(
                torch.tensor(end), 0
            )
        loss = torch.nn.functional.smooth_l1_loss(pred, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        if self.steps % 20 == 0:
            self.target.load_state_dict(self.net.state_dict())
        return loss.item()


def search(method, axes, budget, seed, evaluate, episode=20, initial=()):
    rng = random.Random(seed)
    ranges = [range(len(v)) for v in axes]
    if method in ("grid_search", "exhaustive"):
        grid = list(itertools.product(*ranges))
        # Последовательно покрываем всю сетку по принципу самой далёкой точки.
        if method == "exhaustive":
            for s in grid:
                evaluate(s)
            return
        env = Environment(axes)
        coords = np.array([env.encode(s) for s in grid])
        dist = np.full(len(grid), np.inf)
        i = 0
        for _ in range(min(budget, len(grid))):
            evaluate(grid[i])
            dist = np.minimum(dist, ((coords - coords[i]) ** 2).sum(1))
            i = int(dist.argmax())
        return
    # Линейный индекс сохраняет порядок itertools.product без копии всей сетки.
    shape = tuple(map(len, axes))
    size = int(np.prod(shape))

    def random_state():
        return tuple(map(int, np.unravel_index(rng.randrange(size), shape)))

    if method == "random_search":
        for _ in range(budget):
            evaluate(random_state())
        return
    if method == "optuna_tpe":
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        for point in initial:
            study.enqueue_trial({str(i): int(x) for i, x in enumerate(point)})
        for _ in range(budget):
            trial = study.ask()
            s = tuple(
                trial.suggest_categorical(str(i), list(v))
                if isinstance(axes[i][0], str)
                else trial.suggest_int(str(i), 0, len(v) - 1)
                for i, v in enumerate(ranges)
            )
            study.tell(trial, evaluate(s))
        return
    env = Environment(axes)
    agent = (
        QLearning(env)
        if method == "q_learning"
        else DQN(env, seed, double=method == "double_dqn")
    )
    for i in range(budget):
        if i % episode == 0:
            s = random_state()
            score = evaluate(s)
            continue
        eps = max(0.05, 1 - 0.95 * i / (budget - 1))
        valid = env.valid(s)
        rng.shuffle(valid)
        if rng.random() < eps:
            a = valid[0]
        else:
            q = agent.values(s)
            a = max(valid, key=lambda j: q[j])
        t = env.move(s, a)
        log = dict(action=a, epsilon=eps)
        new = evaluate(t, log)
        log["reward"] = new - score
        log["loss"] = agent.learn(
            s,
            a,
            new - score,
            t,
            env.valid(t),
            (i + 1) % episode == 0 or i + 1 == budget,
        )
        s, score = t, new
    return agent

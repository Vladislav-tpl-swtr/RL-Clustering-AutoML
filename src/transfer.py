"""Перенос стратегии поиска DBSCAN между двумерными задачами."""

import hashlib, json, random, time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import torch
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.neighbors import NearestNeighbors
from .search import Environment, DQN, search
from .models import build, fit, evaluate

ROOT = Path("results/transfer")
SOURCE = "https://cs.joensuu.fi/sipu/datasets/"
FILES = {
    "Aggregation.txt": "216ae781417468a749f9d265a17004ac300055c7cea7b0d4d4731dde895ab187",
    "flame.txt": "1be9b0826ff867abe49726f5e738548dc4f000e37c4af946a497fd26b1bbb1d7",
    "jain.txt": "8df07103b9f0b72b523eedaac75ca445f2e9c1712c023ae13f0796c80e82660f",
    "pathbased.txt": "ccd8899ce5e9a0fc881b6067c392c1e480e0d8ae5b500fe18847d7f188efde34",
    "spiral.txt": "14aac0a6ba90a8ef01ab333e7be232f49b666c75138830e1d91d75c4d0f29902",
}
CHECKS = [10, 25, 50, 100]
METHODS = [
    "grid_search",
    "random_search",
    "optuna_tpe",
    "warm_tpe",
    "dqn",
    "double_dqn",
    "pretrained_dqn",
    "pretrained_double_dqn",
]


def normalize(X):
    X = X - X.mean(axis=0)
    return X / X.std()


def benchmark(filename):
    path = Path("data/transfer") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(SOURCE + filename, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != FILES[filename]:
            raise ValueError(filename)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[filename]:
        raise ValueError(f"Контрольная сумма файла {path} отличается от эталона")
    data = np.loadtxt(path)
    return normalize(data[:, :2]), data[:, 2].astype(int)


def synthetic(i):
    rng = np.random.default_rng(10000 + i)
    n = int(rng.integers(210, 480))
    kw = dict(n_samples=n, random_state=10000 + i)
    if i % 4 == 0:
        X = make_moons(noise=rng.uniform(0.02, 0.17), **kw)[0]
    elif i % 4 == 1:
        X = make_circles(
            noise=rng.uniform(0.01, 0.12), factor=rng.uniform(0.25, 0.8), **kw
        )[0]
    else:
        k = int(rng.integers(2, 10))
        X = make_blobs(centers=k, cluster_std=rng.uniform(0.2, 2, k), **kw)[0]
        if i % 4 == 3:
            X = X @ np.array([[1, 0.7], [0.3, 0.5]])
    X = normalize(X)
    count = int(n * rng.uniform(0, 0.1))
    return normalize(np.vstack([X, rng.uniform(-2.5, 2.5, (count, 2))]))


def context(X):
    dist = NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, -1]
    return (
        len(X) / 1000,
        *np.quantile(dist, [0.1, 0.5, 0.9]),
        np.linalg.eigvalsh(np.cov(X.T))[0],
    )


class TransferEnv(Environment):
    def encode(self, state):
        # Буфер сохраняет признаки именно той задачи, где получен переход.
        return super().encode(state[:3]) + list(state[3:] or (0,) * 6)


def rollout(agent, features, request, seed, budget, training=False):
    rng = random.Random(seed)
    env = agent.env
    for step in range(budget):
        if step % 20 == 0:
            s = tuple(rng.randrange(len(a)) for a in env.axes)
            score = request(s)
            continue
        eps = 0.5 if training else 0.2 - 0.15 * step / (budget - 1)
        valid = env.valid(s)
        rng.shuffle(valid)
        state = s + features + (score,)
        if rng.random() < eps:
            a = valid[0]
        else:
            q = agent.values(state)
            a = max(valid, key=lambda j: q[j])
        t = env.move(s, a)
        log = dict(action=a, epsilon=eps)
        new = request(t, log)
        log["reward"] = new - score
        log["loss"] = agent.learn(
            state,
            a,
            new - score,
            t + features + (new,),
            env.valid(t),
            (step + 1) % 20 == 0 or step + 1 == budget,
        )
        s, score = t, new


def pretrain(method):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / (method + ".pt")
    if path.exists():
        return torch.load(path, weights_only=True, map_location="cpu")
    start = time.perf_counter()
    tasks = []
    for i in range(100):
        X = synthetic(i)
        axes, decode = build("dbscan", X)
        if i == 0:
            agent = DQN(TransferEnv(axes), 2026, double=method == "double_dqn")
        scores = {}

        def request(s, log=None):
            if s not in scores:
                scores[s] = float(evaluate(X, fit("dbscan", X, decode(s)))["score"])
            return scores[s]

        rollout(agent, context(X), request, 20000 + i, 40, True)
        best = max(scores, key=scores.get)
        tasks.append(dict(task=i, winner=best, best=scores[best], unique=len(scores)))
        if (i + 1) % 20 == 0:
            print(method, "обучено задач", i + 1, flush=True)
    record = dict(
        weights=agent.net.state_dict(),
        tasks=tasks,
        seconds=time.perf_counter() - start,
        requests=4000,
    )
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(path)
    return record


def warm_start(records):
    votes = Counter(
        tuple(t["winner"])
        for r in records.values()
        for t in r["tasks"]
        if t["best"] >= 0
    )
    return [s for s, _ in votes.most_common(5)]


def experiment(filename):
    name = Path(filename).stem.lower()
    X, y = benchmark(filename)
    axes, decode = build("dbscan", X)
    features = context(X)
    records = {m: pretrain(m) for m in ("dqn", "double_dqn")}
    starts = warm_start(records)
    cache = {}
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    for method in METHODS:
        for seed in range(42, 43 if method == "grid_search" else 52):
            path = folder / f"{method}-{seed}.json"
            if path.exists():
                continue
            logrows = []
            begin = time.perf_counter()

            def request(s, log=None):
                if s not in cache:
                    cache[s] = float(evaluate(X, fit("dbscan", X, decode(s)))["score"])
                logrows.append(
                    dict(step=len(logrows) + 1, state=s, score=cache[s], rl=log)
                )
                return cache[s]

            if method in ("optuna_tpe", "warm_tpe", "random_search", "grid_search"):
                search(
                    "optuna_tpe" if method == "warm_tpe" else method,
                    axes,
                    100,
                    seed,
                    request,
                    initial=starts if method == "warm_tpe" else (),
                )
            else:
                algo = method.removeprefix("pretrained_")
                agent = DQN(TransferEnv(axes), seed, double=algo == "double_dqn")
                if method.startswith("pretrained_"):
                    for net in (agent.net, agent.target):
                        net.load_state_dict(records[algo]["weights"])
                rollout(agent, features, request, seed, 100)
            elapsed = time.perf_counter() - begin
            assert len(logrows) == 100
            rows = []
            for budget in CHECKS:
                sub = logrows[:budget]
                top = max(sub, key=lambda x: x["score"])
                params = decode(top["state"])
                labels = fit("dbscan", X, params)
                result = evaluate(X, labels, y, True)
                assert np.isclose(result["score"], top["score"])
                rows.append(
                    dict(
                        budget=budget,
                        unique=len({r["state"] for r in sub}),
                        **params,
                        **result,
                    )
                )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        dataset=name,
                        method=method,
                        seed=seed,
                        seconds_cached=elapsed,
                        rows=rows,
                        history=logrows,
                    )
                )
            )
            tmp.replace(path)
        print(name, method, "готово", flush=True)


def run_transfer(workers, report_only=False):
    from concurrent.futures import ProcessPoolExecutor

    if not report_only:
        for filename in FILES:
            benchmark(filename)
        for method in ("dqn", "double_dqn"):
            pretrain(method)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(experiment, FILES))
    from .transfer_report import report

    report()

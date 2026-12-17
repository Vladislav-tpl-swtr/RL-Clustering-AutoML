import sqlite3, json, hashlib, math, sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import sklearn, optuna, torch
from .models import build, fit, evaluate
from .data import load
from .search import search


def run(job):
    name, model, mode, cfg, workers, *extra = job
    if extra:
        from .har import pipeline

        X, y = extra[0]
        axes, decode, predict = pipeline(model, X, name == "har_wide")
    else:
        X, y = load(name)
        axes, decode = build(model, X)

        def predict(p):
            return fit(model, X, p)

    size = math.prod(map(len, axes))
    folder = Path("results") / mode / f"{name}-{model}"
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "runs.sqlite")
    meta = dict(
        config=cfg,
        workers=workers,
        shape=X.shape,
        sha=hashlib.sha256(X.tobytes()).hexdigest(),
        python=sys.version,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        torch=torch.__version__,
        optuna=optuna.__version__,
        version=1,
    )
    stamp = folder / "settings.json"
    content = json.dumps(meta, indent=2)
    if stamp.exists() and stamp.read_text() != content:
        raise RuntimeError(
            f"Изменились условия. Перенесите {folder} в архив или верните прежние настройки."
        )
    stamp.write_text(content)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS cache(params TEXT PRIMARY KEY,score REAL,seconds REAL);
    CREATE TABLE IF NOT EXISTS runs(method TEXT,seed INT,seconds REAL,history TEXT,summary TEXT,PRIMARY KEY(method,seed));
    """)
    methods = ["exhaustive"] if mode == "exhaustive" else cfg["methods"]
    for method in methods:
        seeds = (
            cfg["seeds"]
            if mode in ("full", "extended", "har")
            and method not in ("grid_search", "exhaustive")
            else [42]
        )
        for seed in seeds:
            if db.execute(
                "SELECT 1 FROM runs WHERE method=? AND seed=?", (method, seed)
            ).fetchone():
                continue
            checks = dict(
                har=cfg["checkpoints"],
                har_pilot=cfg["checkpoints"],
                debug=[25],
                pilot=[25],
                full=cfg["checkpoints"],
                extended=[500, 1000],
                exhaustive=[size],
            )[mode]
            if method == "grid_search":
                checks = sorted(set(min(n, size) for n in checks))
            if extra:
                print(name, model, method, seed, "начало", flush=True)
            history = []
            best = -2
            start = clock()
            overhead = 0.0

            def request(s, log=None):
                nonlocal best, overhead
                t = clock()
                p = decode(s)
                key = json.dumps(p)
                cached = db.execute(
                    "SELECT score,seconds FROM cache WHERE params=?", (key,)
                ).fetchone()
                if cached:
                    score, cost = cached
                else:
                    before = clock()
                    score = float(evaluate(X, predict(p))["score"])
                    cost = clock() - before
                    db.execute("INSERT INTO cache VALUES(?,?,?)", (key, score, cost))
                    if len(history) % 25 == 0:
                        db.commit()
                best = max(best, score)
                history.append(
                    dict(
                        step=len(history) + 1,
                        params=p,
                        score=score,
                        best=best,
                        hit=bool(cached),
                        cost=cost,
                        rl=log,
                    )
                )
                if extra and len(history) % 100 == 0:
                    print(
                        name,
                        model,
                        method,
                        seed,
                        f"{len(history)}/{max(checks)}",
                        flush=True,
                    )
                overhead += clock() - t
                return score

            agent = search(method, axes, max(checks), seed, request, cfg["episode"])
            elapsed = clock() - start
            if method in ("dqn", "double_dqn"):
                torch.save(agent.net.state_dict(), folder / f"{method}-{seed}.pt")
            if method == "q_learning":
                (folder / f"q-{seed}.json").write_text(
                    json.dumps({str(k): v.tolist() for k, v in agent.q.items()})
                )
            rows = []
            for n in checks:
                sub = history[:n]
                top = max(sub, key=lambda x: x["score"])
                labels = predict(top["params"])
                stats = evaluate(X, labels, y, True)
                assert np.isclose(top["score"], stats["score"])
                rows.append(
                    dict(
                        budget=n,
                        params=top["params"],
                        auc=np.mean([v["best"] for v in sub]),
                        unique=len({json.dumps(v["params"]) for v in sub}),
                        **stats,
                    )
                )
            summary = dict(
                rows=rows,
                optimizer_seconds=elapsed - overhead,
                estimated_uncached_seconds=elapsed
                - overhead
                + sum(t["cost"] for t in history),
            )
            db.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?)",
                (method, seed, elapsed, json.dumps(history), json.dumps(summary)),
            )
            db.commit()
            print(name, model, method, seed, len(history), round(best, 4), flush=True)
    db.close()

from pathlib import Path
import sqlite3, json, zipfile
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load, retail
from .models import fit


def save(fig, base):
    for ext in ["png", "svg"]:
        fig.savefig(base.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def read(folder):
    for db in sorted(folder.glob("*/runs.sqlite")):
        d, m = db.parent.name.split("-")
        con = sqlite3.connect(db)
        for method, seed, seconds, h, s in con.execute("SELECT * FROM runs"):
            yield (
                dict(dataset=d, model=m, method=method, seed=seed, seconds=seconds),
                json.loads(h),
                json.loads(s),
            )
        con.close()


def report(mode):
    base = Path("results") / mode
    out = base / "report"
    out.mkdir(parents=True, exist_ok=True)
    opt = {
        (k["dataset"], k["model"]): s["rows"][-1]["score"]
        for k, h, s in read(Path("results/exhaustive"))
    }
    rows = []
    trials = []
    times = []
    for k, h, s in read(base):
        optimum = opt.get((k["dataset"], k["model"]))
        for row in s.pop("rows"):
            rows.append(
                {
                    **k,
                    **row,
                    "regret": None if optimum is None else optimum - row["score"],
                }
            )
        times.append({**k, **s})
        for v in h:
            log = v.pop("rl") or {}
            trials.append({**k, **v, **log})
    if not rows:
        print("Пока нет завершённых запусков.")
        return
    df = pd.DataFrame(rows)
    hist = pd.DataFrame(trials)
    keys = ["dataset", "model", "method", "budget"]
    agg = df.groupby(keys).score.agg(["count", "mean", "median", "std"]).reset_index()
    for file, table in [
        ("trials", hist),
        ("results", df),
        ("summary", agg),
        ("timing", pd.DataFrame(times)),
    ]:
        table.to_csv(out / (file + ".csv"), index=False, encoding="utf-8-sig")
    if mode == "pilot" and len(times) == 100:
        # Первая оценка объёма вычислений с учётом общего кеша.
        workers = json.loads(next(base.glob("*/settings.json")).read_text())["workers"]
        budget = [336, 480, 960, 1680]
        sizes = dict(zip(["kmeans", "dbscan", "hdbscan", "gmm"], budget))
        compute = sum(
            sizes[m] * g.cost.mean() for (_, m), g in hist.groupby(["dataset", "model"])
        )
        optimizer = sum(
            t["optimizer_seconds"] * (1 if t["method"] == "grid_search" else 10) * 8
            for t in times
        )
        print(
            f"Грубый ориентир для основной серии при полном заполнении кеша и идеальном распределении нагрузки: {(compute + optimizer) / workers / 3600:.2f} ч. Время может сильно отличаться."
        )
    for d, frame in hist.groupby("dataset"):
        fig, axs = plt.subplots(
            1,
            frame.model.nunique(),
            figsize=(5 * frame.model.nunique(), 4),
            squeeze=False,
            layout="constrained",
        )
        for ax, (model, g) in zip(axs.flat, frame.groupby("model")):
            for method, b in g.groupby("method"):
                ax.plot(b.groupby("step").best.mean(), label=method)
            ax.set(title=model, xlabel="Число оценок", ylabel="Лучшее F в среднем")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
            if model == "dbscan" and "q_learning" in g.method.values:
                f, sub = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
                for a, (metric, part) in zip(
                    sub, g.groupby(g.params.map(lambda p: p["metric"]))
                ):
                    x = part.params.map(lambda p: p["eps"])
                    y = part.params.map(lambda p: p["min_samples"])
                    sc = a.scatter(x, y, c=part.score, cmap="viridis", vmin=0, vmax=1)
                    f.colorbar(sc, ax=a, label="F (штрафы показаны как 0)")
                    a.set(
                        xscale="log", title=metric, xlabel="eps", ylabel="min_samples"
                    )
                save(f, out / (d + "_dbscan"))
                f, sub = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
                for col, method in enumerate(["q_learning", "dqn"]):
                    trace = g[g.method == method]
                    trace = trace[trace.seed == trace.seed.min()]
                    for row, key in enumerate(["eps", "min_samples"]):
                        a = sub[row, col]
                        values = trace.params.map(lambda p: p[key])
                        a.plot(trace.step, values, color="#888", lw=0.8)
                        for metric, part in trace.groupby(
                            trace.params.map(lambda p: p["metric"])
                        ):
                            a.scatter(
                                part.step, values.loc[part.index], label=metric, s=12
                            )
                        a.set(ylabel=key, xlabel="Шаг", title=method)
                        if row == 0:
                            a.set_yscale("log")
                            a.legend()
                f.suptitle(d + " · DBSCAN · траектории первого запуска")
                save(f, out / (d + "_paths"))
        fig.suptitle(d + " · " + mode)
        save(fig, out / (d + "_search"))
    rl = hist[hist.method.isin(["dqn", "q_learning", "double_dqn"])]
    if not rl.empty and "reward" in rl:
        fig, ax = plt.subplots(figsize=(9, 4))
        for method, g in rl.groupby("method"):
            ax.plot(g.groupby("step").reward.mean().fillna(0).cumsum(), label=method)
        ax.legend()
        ax.set(xlabel="Шаг", ylabel="Средняя накопленная награда", title=mode)
        save(fig, out / "reward")

    # Для рисунков берём медианный запуск лучшего по медиане метода.
    def representative(d, m):
        part = df[(df.dataset == d) & (df.model == m)]
        if part.empty:
            return
        part = part[part.budget == part.budget.max()]
        method = part.groupby("method").score.median().idxmax()
        part = part[part.method == method].sort_values("score")
        return part.iloc[len(part) // 2]

    models = ["kmeans", "dbscan", "hdbscan", "gmm"]
    if mode.startswith("har"):
        # Средние считаем сначала внутри каждой модели.
        table = agg.pivot_table(
            index=["dataset", "model", "budget"], columns="method", values="mean"
        )
        table.to_csv(out / "har_comparison.csv", encoding="utf-8-sig")
        fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for ax, key, title in zip(
            axs,
            ["score", "ari"],
            ["Целевая функция F", "Согласие с метками активности (ARI)"],
        ):
            budget = 25 if mode == "har_pilot" else 200
            last = df[df.budget == budget]
            data = last.groupby(["dataset", "model", "method"])[key].mean().unstack()
            data.plot.bar(ax=ax, rot=55)
            ax.set(title=title, xlabel="", ylabel=key)
            ax.legend(fontsize=7)
        fig.suptitle(f"UCI HAR · бюджет {budget} оценок")
        save(fig, out / "har_quality")
    else:
        fig, axes = plt.subplots(3, 4, figsize=(14, 10), layout="constrained")
        for i, d in enumerate(["blobs", "moons", "circles"]):
            X, _ = load(d)
            for ax, m in zip(axes[i], models):
                ax.axis("off")
                r = representative(d, m)
                if r is None:
                    continue
                l = fit(m, X, r.params)
                ax.scatter(
                    *X.T,
                    c=["#aaa" if j < 0 else plt.cm.tab20(int(j) % 20) for j in l],
                    s=5,
                )
                ax.set_aspect("equal")
                ax.set_title(
                    f"{d} · {m}\n{r.method}   F {r.score:.2f}   ARI {r.ari:.2f}",
                    fontsize=10,
                )
        fig.suptitle("Кластеры на синтетических данных · " + mode)
        save(fig, out / "matrix")
    if "online_retail" in df.dataset.values:
        import plotly.express as px

        X, _ = load("online_retail")
        for m in models:
            r = representative("online_retail", m)
            if r is None:
                continue
            raw = retail()
            raw["cluster"] = fit(m, X, r.params).astype(str)
            raw.groupby("cluster").agg(
                customers=("R", "size"),
                days=("R", "median"),
                orders=("F", "median"),
                spending=("M", "median"),
            ).to_csv(out / f"rfm_{m}.csv")
            px.scatter_3d(
                raw,
                x="R",
                y="F",
                z="M",
                color="cluster",
                log_y=True,
                log_z=True,
                title=f"Online Retail · {m} · {r.method} · {mode}",
            ).write_html(out / f"rfm_{m}.html")
    with zipfile.ZipFile(base / "report.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in list(out.glob("*")) + list(base.glob("*/settings.json")):
            z.write(p, p.relative_to(base))
    print("Отчёт", base / "report.zip", len(times), "запусков")

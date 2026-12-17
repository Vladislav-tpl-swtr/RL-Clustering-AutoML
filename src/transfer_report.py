"""Проверка полноты и сводные показатели переноса."""

import json, zipfile, sys
import numpy as np
import pandas as pd
import sklearn, torch, optuna
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .transfer import ROOT, FILES, METHODS, CHECKS, warm_start


def report():
    rows = []
    history = []
    for f in FILES:
        name = f.split(".")[0].lower()
        for method in METHODS:
            for seed in range(42, 43 if method == "grid_search" else 52):
                path = ROOT / name / f"{method}-{seed}.json"
                if not path.exists():
                    raise RuntimeError(f"Нет {path}. Продолжите серию пунктом 9.")
                record = json.loads(path.read_text())
                steps = record["history"]
                assert [v["step"] for v in steps] == list(range(1, 101))
                assert [r["budget"] for r in record["rows"]] == CHECKS
                key = dict(dataset=name, method=method, seed=seed)
                for r in record["rows"]:
                    assert np.isclose(
                        r["score"], max(t["score"] for t in steps[: r["budget"]])
                    )
                    rows.append(dict(**key, **r))
                for step in steps:
                    history.append(
                        dict(
                            **key,
                            step=step["step"],
                            state=step["state"],
                            score=step["score"],
                            **(step["rl"] or {}),
                        )
                    )
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    records = {
        m: torch.load(ROOT / (m + ".pt"), weights_only=True, map_location="cpu")
        for m in ["dqn", "double_dqn"]
    }
    settings = dict(
        source_files=FILES,
        python=sys.version,
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        optuna=optuna.__version__,
        numpy=np.__version__,
        initial=warm_start(records),
        pretraining={
            m: {k: v for k, v in rec.items() if k != "weights"}
            for m, rec in records.items()
        },
    )
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["dataset", "method", "budget"])
        .agg(
            mean_F=("score", "mean"),
            sd_F=("score", "std"),
            median_F=("score", "median"),
            ari=("ari", "mean"),
            nmi=("nmi", "mean"),
            invalid=("score", lambda s: (s < 0).sum()),
        )
        .reset_index()
    )
    overall = (
        agg.groupby(["method", "budget"])[["mean_F", "ari", "nmi"]].mean().reset_index()
    )
    for title, table in [
        ("trials", pd.DataFrame(history)),
        ("results", df),
        ("summary", agg),
        ("overall", overall),
    ]:
        table.to_csv(out / (title + ".csv"), index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, metric, title in zip(
        axes, ["mean_F", "ari"], ["Целевая функция F", "Согласие с классами (ARI)"]
    ):
        for i, m in enumerate(METHODS):
            sub = overall[overall.method == m]
            ax.plot(
                sub.budget,
                sub[metric],
                marker="o",
                label=m,
                ls="--" if i in [3, 6, 7] else "-",
            )
        ax.set(title=title, xticks=CHECKS, xlabel="Число оценок DBSCAN")
        ax.grid(alpha=0.25)
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.suptitle("Перенос опыта · среднее по пяти тестовым наборам")
    for ext in ["png", "svg"]:
        fig.savefig(out / ("comparison." + ext), dpi=300)
    plt.close(fig)
    with zipfile.ZipFile(ROOT / "report.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.glob("*"):
            z.write(p, "report/" + p.name)
    print("Готово", ROOT / "report.zip", len(history), "оценок")

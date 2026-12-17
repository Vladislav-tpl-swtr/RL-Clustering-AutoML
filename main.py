import os

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import argparse, itertools, yaml
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf8"))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "debug",
            "pilot",
            "full",
            "extended",
            "exhaustive",
            "transfer",
            "har_pilot",
            "har",
        ],
        default="debug",
    )
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--dataset", choices=cfg["datasets"] + ["har_base", "har_wide"])
    parser.add_argument("--model", choices=cfg["models"])
    a = parser.parse_args()
    if a.mode == "transfer":
        if a.dataset or a.model:
            parser.error("Для переноса фиксированы пять наборов и DBSCAN")
        from src.transfer import run_transfer

        return run_transfer(a.workers, a.report)
    if a.report:
        from src.report import report

        return report(a.mode)
    from src.runner import run
    from src.data import retail

    names = cfg["datasets"]
    models = cfg["models"]
    if a.mode in ("har", "har_pilot"):
        names = ["har_base", "har_wide"]
        cfg = dict(
            cfg,
            datasets=names,
            methods=cfg["methods"] + ["double_dqn"],
            checkpoints=[25] if a.mode == "har_pilot" else [100, 200, 500, 1000],
            sample_size=300 if a.mode == "har_pilot" else 1000,
        )
    if a.mode == "debug":
        names, models = ["moons"], ["dbscan"]
    if a.mode == "extended":
        models = ["dbscan"]
    if a.mode == "exhaustive":
        names = ["blobs", "moons", "circles"]
    jobs = [
        (d, m, a.mode, cfg, a.workers)
        for d, m in itertools.product(names, models)
        if a.dataset in (d, None) and a.model in (m, None)
    ]
    if not jobs:
        parser.error("Нет задач для этого режима")
    if any(j[0] == "online_retail" for j in jobs):
        retail()
    if a.mode.startswith("har"):
        from src.har import sample

        data = sample(cfg["sample_size"])
        jobs = [(*job, data) for job in jobs]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=min(len(jobs), a.workers)) as pool:
        list(pool.map(run, jobs))
    print("Серия завершена за", round(perf_counter() - start, 1), "с.")
    from src.report import report

    report(a.mode)


if __name__ == "__main__":
    main()

"""Данные UCI HAR и совместный поиск предобработки и параметров модели."""

from pathlib import Path
from urllib.request import urlretrieve
import hashlib, io, zipfile
from functools import lru_cache
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from .models import build, fit

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
SCALERS = {
    "none": None,
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}
DIMS = [10, 20, 30, 50, 75, 100, 150, 561]


def sample(n):
    path = Path("data/har.zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        print("Загрузка UCI HAR (61 МБ)…", flush=True)
        tmp = path.with_suffix(".part")
        urlretrieve(URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise ValueError("Не совпала контрольная сумма UCI HAR")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(
            "Проверьте data/har.zip, контрольная сумма отличается от UCI HAR"
        )
    with (
        zipfile.ZipFile(path) as outer,
        zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
    ):

        def read(key):
            return np.concatenate(
                [
                    np.loadtxt(z.open(f"UCI HAR Dataset/{part}/{key}_{part}.txt"))
                    for part in ("train", "test")
                ]
            )

        X, y = read("X"), read("y").astype(int)
    if (
        X.shape != (10299, 561)
        or y.shape != (10299,)
        or not np.isfinite(X).all()
        or set(y) != set(range(1, 7))
    ):
        raise ValueError("Неожиданный формат UCI HAR")
    idx = np.random.default_rng(42).permutation(len(X))[:n]
    return np.ascontiguousarray(X[idx]), y[idx]


def pipeline(model, X, wide):
    @lru_cache(maxsize=4)
    def scaled(key):
        cls = SCALERS[key]
        return X if cls is None else cls().fit_transform(X)

    @lru_cache(maxsize=4)
    def projected(key):
        return PCA(n_components=150, svd_solver="full").fit_transform(scaled(key))

    def matrix(key, d):
        return scaled(key) if d == 561 else projected(key)[:, :d]

    @lru_cache(maxsize=32)
    def base(key, d):
        return build(model, matrix(key, d))

    axes, original = base("none", 561)
    if wide:
        if model in ("kmeans", "gmm"):
            axes[0] = list(range(2, 31))
        axes = axes + [list(SCALERS), DIMS]

    def decode(state):
        if not wide:
            return original(state)
        key, d = axes[-2][state[-2]], DIMS[state[-1]]
        if model in ("kmeans", "gmm"):
            p = original((0, *state[1:-2]))
            p["n_clusters" if model == "kmeans" else "n_components"] = axes[0][state[0]]
        else:
            p = base(key, d)[1](state[:-2])
        return dict(p, scaler=key, dimensions=d)

    def predict(params):
        p = params.copy()
        Z = matrix(p.pop("scaler", "none"), p.pop("dimensions", 561))
        return fit(model, Z, p)

    return axes, decode, predict

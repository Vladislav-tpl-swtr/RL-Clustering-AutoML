import numpy as np
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn import metrics as m


def space(model, X):
    k = list(range(2, 16))
    if model == "kmeans":
        return dict(
            n_clusters=k,
            init=["k-means++", "random"],
            n_init=[5, 10, 15, 20],
            max_iter=[100, 200, 300],
        )
    if model == "gmm":
        return dict(
            n_components=k,
            covariance_type=["full", "tied", "diag", "spherical"],
            reg_covar=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
            n_init=[1, 3, 5],
            init_params=["kmeans", "random"],
        )
    metrics = ["euclidean", "manhattan"]
    scales = {}
    for metric in metrics:
        d = NearestNeighbors(n_neighbors=30, metric=metric).fit(X).kneighbors(X)[0]
        lo = max(1e-9, np.quantile(d[:, 2], 0.05))
        hi = max(2 * lo, 1.3 * np.quantile(d[:, -1], 0.98))
        scales[metric] = (
            np.geomspace(lo, hi, 30) if model == "dbscan" else np.linspace(0, hi, 5)
        )
    if model == "dbscan":
        axes = dict(
            eps=list(range(30)),
            min_samples=[3, 5, 7, 10, 15, 20, 25, 30],
            metric=metrics,
        )
    else:
        axes = dict(
            min_cluster_size=[5, 10, 15, 20, 30, 50, 75, 100],
            min_samples=[3, 5, 10, 15, 20, 30],
            cluster_selection_method=["eom", "leaf"],
            metric=metrics,
            cluster_selection_epsilon=list(range(5)),
        )
    return axes, scales


def build(model, X):
    s = space(model, X)
    axes, scales = s if isinstance(s, tuple) else (s, None)

    def decode(state):
        params = {k: v[i] for (k, v), i in zip(axes.items(), state)}
        if scales:
            key = "eps" if model == "dbscan" else "cluster_selection_epsilon"
            params[key] = float(scales[params["metric"]][params[key]])
        return params

    return list(axes.values()), decode


def fit(model, X, p):
    cls = dict(kmeans=KMeans, gmm=GaussianMixture, dbscan=DBSCAN, hdbscan=HDBSCAN)[
        model
    ]
    extra = dict(random_state=42) if model in ("kmeans", "gmm") else dict(n_jobs=1)
    if model == "hdbscan":
        extra["copy"] = True
    return cls(**p, **extra).fit_predict(X)


def evaluate(X, l, y=None, details=False):
    mask = l >= 0
    z = l[mask]
    k = len(np.unique(z))
    valid = 1 < k < len(z)
    s = float(m.silhouette_score(X[mask], z)) if valid else None
    r = dict(
        score=(s + 1) * 0.5 * mask.mean() if valid else -1,
        silhouette=s,
        noise=1 - mask.mean(),
        clusters=k,
    )
    if details:
        r.update(
            dbi=m.davies_bouldin_score(X[mask], z) if valid else None,
            chi=m.calinski_harabasz_score(X[mask], z) if valid else None,
            ari=m.adjusted_rand_score(y, l) if y is not None else None,
            nmi=m.normalized_mutual_info_score(y, l) if y is not None else None,
        )
    return r

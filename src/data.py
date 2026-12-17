from pathlib import Path
from urllib.request import urlretrieve
import hashlib, zipfile, io
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, make_blobs, make_moons, make_circles
from sklearn.preprocessing import StandardScaler


def retail():
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    file = folder / "rfm.csv"
    if not file.exists():
        archive = folder / "retail.zip"
        if not archive.exists():
            print("Загрузка Online Retail с сайта UCI…", flush=True)
            urlretrieve(
                "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
                archive,
            )
        if (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            != "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
        ):
            raise ValueError(
                "Проверьте data/retail.zip. Контрольная сумма архива UCI изменилась."
            )
        print("Подготовка RFM. Чтение Excel может занять несколько минут…", flush=True)
        with zipfile.ZipFile(archive) as z:
            df = pd.read_excel(io.BytesIO(z.read("Online Retail.xlsx")))
        clean = df.dropna(subset=["CustomerID"]).drop_duplicates()
        clean = clean[
            (clean.Quantity > 0)
            & (clean.UnitPrice > 0)
            & ~clean.InvoiceNo.astype(str).str.startswith("C")
        ].copy()
        clean["value"] = clean.Quantity * clean.UnitPrice
        day = clean.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
        rfm = clean.groupby("CustomerID").agg(
            R=("InvoiceDate", "max"), F=("InvoiceNo", "nunique"), M=("value", "sum")
        )
        rfm.R = (day - rfm.R.dt.normalize()).dt.days
        rfm.to_csv(folder / "rfm.tmp", index=False)
        (folder / "rfm.tmp").replace(file)
        print(len(df), "строк, после очистки", len(clean), "покупателей", len(rfm))
    return pd.read_csv(file)


def load(name):
    if name == "online_retail":
        return StandardScaler().fit_transform(np.log1p(retail())), None
    if name == "digits":
        X, y = load_digits(return_X_y=True)
        return X / 16, y
    func, params = {
        "blobs": (make_blobs, dict(centers=4, cluster_std=1.2)),
        "moons": (make_moons, dict(noise=0.08)),
        "circles": (make_circles, dict(noise=0.05, factor=0.5)),
    }[name]
    X, y = func(n_samples=1000, random_state=42, **params)
    X -= X.mean(axis=0)
    return X / X.std(), y

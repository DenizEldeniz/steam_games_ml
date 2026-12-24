"""Veriden öğrenen (fit edilen) tüm dönüşümler.

Bu modüldeki her sınıfın ``fit`` metodu SADECE eğitim (train) verisiyle
çağrılır; test verisine yalnızca ``transform`` uygulanır. Böylece test
setinden hiçbir bilgi (frekans, medyan, sayım...) modele sızmaz.

Notebook 03 (ana deney) ve Notebook 07 (zamansal doğrulama) aynı kodu
kullanır; iki deney arasında ön işleme farkı olmaz.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

RAW_COLS = ["genres_raw", "categories_raw", "publisher", "developer"]


def slug(value):
    """'Single-player' -> 'single_player' (Python'a uygun sütun adı)."""
    for old, new in [(" ", "_"), ("-", "_"), ("/", "_"), ("&", "and")]:
        value = value.replace(old, new)
    return value.lower()


def _split_items(series):
    """'Action,Indie' -> {'Action', 'Indie'}; boş hücre -> None."""
    return series.str.split(",").apply(
        lambda items: {i.strip() for i in items} if isinstance(items, list)
        else None)


def _top_values(series, n):
    """Virgülle ayrılmış listelerde en sık geçen n değer."""
    exploded = series.str.split(",").explode().str.strip()
    return exploded.value_counts().head(n).index.tolist()


def _multi_hot(series, vocab, prefix):
    """Her sözlük değeri için 0/1 sütun; ham hücre boşsa NaN (0 değil!)."""
    sets = _split_items(series)
    out = pd.DataFrame(index=series.index)
    for value in vocab:
        out[prefix + slug(value)] = sets.apply(
            lambda s, v=value: np.nan if s is None else float(v in s))
    return out


class FeatureBuilder:
    """Veri geneline bakan özellikleri train'den öğrenip uygular.

    Öğrenilenler (hepsi sadece train'den):
    - En sık ``top_genres`` tür ve ``top_categories`` kategori (multi-hot)
    - En büyük ``top_publishers`` yayıncı (``publisher_top``)
    - Yayıncı / geliştirici başına oyun sayısı (stüdyo büyüklüğü)

    Stüdyo sayımlarında bir oyun kendisini saymaz: train oyunları için
    "train'deki DİĞER oyun sayısı", test oyunları için "train'deki oyun
    sayısı" kullanılır. Böylece iki grup için tanım birebir aynıdır.
    """

    def __init__(self, top_genres=15, top_categories=20, top_publishers=30):
        self.top_genres = top_genres
        self.top_categories = top_categories
        self.top_publishers = top_publishers

    def fit(self, frame):
        self.genres_ = _top_values(frame["genres_raw"], self.top_genres)
        self.categories_ = _top_values(frame["categories_raw"],
                                       self.top_categories)
        self.publishers_ = (frame["publisher"].value_counts()
                            .head(self.top_publishers).index.tolist())
        self.pub_counts_ = frame["publisher"].value_counts()
        self.dev_counts_ = frame["developer"].value_counts()
        self.train_index_ = frame.index
        return self

    def transform(self, frame):
        out = frame.drop(columns=RAW_COLS).copy()
        out = out.join(_multi_hot(frame["genres_raw"], self.genres_,
                                  "genre_"))
        out = out.join(_multi_hot(frame["categories_raw"], self.categories_,
                                  "cat_"))

        pub, dev = frame["publisher"], frame["developer"]
        out["publisher_top"] = np.where(pub.isin(self.publishers_), pub,
                                        "Other")
        out.loc[pub.isna(), "publisher_top"] = np.nan

        is_train_row = frame.index.isin(self.train_index_).astype(int)
        for name, values, counts in [("publisher_n_games", pub,
                                      self.pub_counts_),
                                     ("developer_n_games", dev,
                                      self.dev_counts_)]:
            out[name] = values.map(counts).fillna(0) - is_train_row
            out.loc[values.isna(), name] = np.nan

        out["self_published"] = (pub == dev).astype(float)
        out.loc[pub.isna() | dev.isna(), "self_published"] = np.nan
        return out

    def genre_columns(self):
        return ["genre_" + slug(v) for v in self.genres_]

    def category_columns(self):
        return ["cat_" + slug(v) for v in self.categories_]


def inject_missing(frame, rng, genre_cols, cat_cols):
    """Gerçekçi kurallarla NaN enjekte eder (MCAR + MAR).

    Koşullar orijinal (eksiltilmemiş) değerlere göre hesaplanır.
    """
    out = frame.copy()
    n = len(frame)

    def mask(prob):
        return rng.random(n) < prob

    out.loc[mask(0.10), "price"] = np.nan                        # MCAR
    out.loc[mask(0.15), "developer_n_games"] = np.nan            # MCAR
    out.loc[mask(np.where(frame["price"] == 0, 0.35, 0.15)),
            "achievements"] = np.nan                             # MAR
    out.loc[mask(np.where(frame["release_year"] < 2020, 0.30, 0.10)),
            "n_languages"] = np.nan                              # MAR
    out.loc[mask(np.where(frame["has_website"] == 0, 0.30, 0.08)),
            "n_screenshots"] = np.nan                            # MAR
    out.loc[mask(np.where(frame["self_published"] == 1, 0.20, 0.08)),
            genre_cols] = np.nan                                 # MAR (blok)
    out.loc[mask(0.12), cat_cols] = np.nan                       # MCAR (blok)
    return out


class BaselineImputer:
    """Sayısal sütunlara medyan, diğerlerine en sık değer (mod)."""

    def __init__(self, num_cols):
        self.num_cols = num_cols

    def fit(self, frame):
        self.other_cols_ = [c for c in frame.columns
                            if c not in self.num_cols]
        self.num_ = SimpleImputer(strategy="median").fit(
            frame[self.num_cols])
        self.other_ = SimpleImputer(strategy="most_frequent").fit(
            frame[self.other_cols_])
        return self

    def transform(self, frame):
        out = frame.copy()
        out[self.num_cols] = self.num_.transform(frame[self.num_cols])
        out[self.other_cols_] = self.other_.transform(frame[self.other_cols_])
        return out


class ScaledImputer:
    """Bir imputer'ı RobustScaler ile ölçeklenmiş uzayda çalıştırır.

    KNN mesafeleri ve MICE regresyonları büyük sayılı sütunlara (örn.
    achievements: 0-9.000) baskın olmasın diye geçici ölçekleme yapılır;
    sonuç orijinal ölçeğe geri döndürülür.
    """

    def __init__(self, imputer, fit_sample=None, seed=42):
        self.imputer = imputer
        self.fit_sample = fit_sample
        self.seed = seed

    def fit(self, frame):
        self.scaler_ = RobustScaler()
        scaled = self.scaler_.fit_transform(frame)
        if self.fit_sample and len(frame) > self.fit_sample:
            idx = np.random.default_rng(self.seed).choice(
                len(frame), self.fit_sample, replace=False)
            scaled = scaled[idx]
        self.imputer.fit(scaled)
        return self

    def transform(self, frame):
        filled = self.imputer.transform(self.scaler_.transform(frame))
        return pd.DataFrame(self.scaler_.inverse_transform(filled),
                            index=frame.index, columns=frame.columns)


def postprocess(frame, binary_cols, num_cols):
    """0/1 sütunları yuvarlar, sayım sütunlarının negatif olmasını önler."""
    out = frame.copy()
    binary_in = [c for c in binary_cols if c in out]
    out[binary_in] = out[binary_in].clip(0, 1).round()
    out[num_cols] = out[num_cols].clip(lower=0)
    return out


class LogRobustScaler(BaseEstimator, TransformerMixin):
    """Sayım sütunlarına log1p, ardından RobustScaler (sklearn uyumlu).

    RobustScaler (x - medyan) / IQR uygular. Değerlerin çoğu 0 olan
    sütunlarda IQR = 0 olur ve RobustScaler o sütunu ölçeklemez; log1p
    dev değerleri önceden sıkıştırarak bu kör noktayı kapatır.
    """

    def __init__(self, num_cols, no_log=("release_year",)):
        self.num_cols = num_cols
        self.no_log = no_log

    def _log(self, X):
        out = X.copy()
        out[self.log_cols_] = np.log1p(out[self.log_cols_])
        return out

    def fit(self, X, y=None):
        self.log_cols_ = [c for c in self.num_cols if c not in self.no_log]
        self.scaler_ = RobustScaler().fit(self._log(X)[self.num_cols])
        return self

    def transform(self, X):
        out = self._log(X)
        out[self.num_cols] = self.scaler_.transform(out[self.num_cols])
        return out

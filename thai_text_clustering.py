"""Thai Text Clustering with TF-IDF and K-Means.

Implementation based on:
Yotanut Boonyo (2025). "Thai Text Clustering with K-Means and TF-IDF in Python
for Educational Applications." Journal of Research Methodology, 38(1), 69-90.

Fixes included compared to the article listing:
- Added missing imports (typing.List/Dict, pythainlp helpers, WordCloud)
- Implemented the missing `plot_2d_scatter()` method using TruncatedSVD
- Added local CLI execution and optional saving to disk (replaces Colab upload)
- Handled missing Thai font files gracefully when generating word clouds
"""

from __future__ import annotations

import argparse
import os
import random
import re
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import pandas as pd
from pythainlp.corpus import thai_stopwords
from pythainlp.tokenize import word_tokenize
from pythainlp.util import normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from wordcloud import WordCloud


DEFAULT_EXTRA_STOPWORDS = {"ไทย", "บาท", "เพจ", "ปี"}


class ThaiTextClustering:
    """Pipeline for preprocessing, TF-IDF vectorization, K-Means clustering,
    evaluation, and visualization of Thai-language text documents."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        max_df: float = 0.25,
        min_df: int = 10,
        sublinear_tf: bool = True,
        stopwords_extra: Optional[set] = None,
        random_state: int = 42,
    ) -> None:
        self.vec_params = dict(
            tokenizer=str.split,
            token_pattern=None,
            ngram_range=ngram_range,
            max_df=max_df,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
        )
        self.random_state = random_state
        self.stop = set(thai_stopwords())
        if stopwords_extra:
            self.stop.update(stopwords_extra)

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.model: Optional[KMeans] = None
        self.X = None
        self.labels = None

    def clean_and_tokenize(self, text: str) -> List[str]:
        """Normalize Thai text, strip non-Thai characters/noise, and tokenize."""
        txt = normalize(str(text))
        txt = re.sub(r"http\S+|@\w+|#\w+|\d+|[^\u0E00-\u0E7F\s]", " ", txt)
        toks = word_tokenize(txt, engine="newmm")
        return [t for t in toks if len(t) > 1 and t not in self.stop]

    def fit_transform(self, docs: List[str]):
        """Tokenize documents and construct the TF-IDF matrix."""
        tokenized = [self.clean_and_tokenize(d) for d in docs]
        docs_str = [" ".join(t) for t in tokenized]
        self.vectorizer = TfidfVectorizer(**self.vec_params)
        self.X = self.vectorizer.fit_transform(docs_str)
        return self.X, tokenized

    def find_best_k(self, ks=range(2, 11)):
        """Compute inertia (Elbow) and Silhouette scores across candidate k values."""
        if self.X is None:
            raise ValueError("Call fit_transform() before find_best_k().")

        valid_ks = [k for k in ks if 1 < k < self.X.shape[0]]
        inertias: List[float] = []
        sils: List[float] = []
        for k in valid_ks:
            km = KMeans(
                n_clusters=k,
                random_state=self.random_state,
                n_init=10,
            ).fit(self.X)
            inertias.append(km.inertia_)
            sils.append(silhouette_score(self.X, km.labels_))
        return valid_ks, inertias, sils

    def fit_kmeans(self, k: int):
        """Fit a K-Means model with k clusters."""
        if self.X is None:
            raise ValueError("Call fit_transform() before fit_kmeans().")

        self.model = KMeans(
            n_clusters=k,
            random_state=self.random_state,
            n_init=10,
        ).fit(self.X)
        self.labels = self.model.labels_
        return self.labels

    def summarize_clusters(self, docs: List[str]) -> pd.DataFrame:
        """Return document count and percentage per cluster."""
        df = pd.DataFrame({"text": docs, "cluster": self.labels})
        counts = df["cluster"].value_counts().sort_index()
        percents = df["cluster"].value_counts(normalize=True).sort_index() * 100
        return pd.DataFrame({"count": counts, "percent": percents.round(2)})

    def top_terms_per_cluster(self, top_n: int = 20) -> Dict[int, List[str]]:
        """Return the top-N highest-weight terms from each cluster centroid."""
        terms = self.vectorizer.get_feature_names_out()
        centers = self.model.cluster_centers_
        result: Dict[int, List[str]] = {}
        for i, center in enumerate(centers):
            idx = center.argsort()[::-1][:top_n]
            result[i] = [terms[j] for j in idx]
        return result

    def sample_docs(self, docs: List[str], n_samples: int = 5) -> None:
        """Print a random sample of documents from each cluster."""
        rng = random.Random(self.random_state)
        df = pd.DataFrame({"text": docs, "cluster": self.labels})
        for c in sorted(df["cluster"].unique()):
            print(f"Cluster {c}")
            docs_c = df[df["cluster"] == c]["text"].tolist()
            for doc in rng.sample(docs_c, min(n_samples, len(docs_c))):
                print(f"  - {doc}")
            print()

    def plot_elbow_silhouette(
        self,
        ks: List[int],
        inertias: List[float],
        sils: List[float],
        save_path: Optional[Path] = None,
        show: bool = True,
    ) -> None:
        """Plot Elbow Method (inertia) and Silhouette Score side by side."""
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(ks, inertias, marker="o")
        plt.title("Elbow Method")
        plt.xlabel("k")
        plt.ylabel("Inertia")

        plt.subplot(1, 2, 2)
        plt.plot(ks, sils, marker="o")
        plt.title("Silhouette Score")
        plt.xlabel("k")
        plt.ylabel("Score")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close()

    def plot_2d_scatter(
        self,
        top_terms: Optional[Dict[int, List[str]]] = None,
        font_path: Optional[str] = None,
        max_legend_terms: int = 3,
        save_path: Optional[Path] = None,
        show: bool = True,
    ) -> None:
        """Reduce TF-IDF matrix to 2D with TruncatedSVD and plot clusters with a legend."""
        if self.X is None or self.labels is None:
            raise ValueError("Call fit_transform() and fit_kmeans() first.")

        svd = TruncatedSVD(n_components=2, random_state=self.random_state)
        coords = svd.fit_transform(self.X)
        unique_clusters = sorted(set(self.labels))
        k = len(unique_clusters)
        cmap = plt.get_cmap("tab10" if k <= 10 else "tab20")
        use_thai_legend = bool(font_path and top_terms)
        legend_prop = FontProperties(fname=font_path) if use_thai_legend else None

        plt.figure(figsize=(10, 6) if use_thai_legend else (8, 6))
        for idx, c in enumerate(unique_clusters):
            mask = self.labels == c
            count = int(mask.sum())
            if use_thai_legend and c in top_terms:
                keywords = ", ".join(top_terms[c][:max_legend_terms])
                label = f"Cluster {c} (n={count}): {keywords}"
            else:
                label = f"Cluster {c} (n={count})"

            plt.scatter(
                coords[mask, 0],
                coords[mask, 1],
                color=cmap(idx % cmap.N),
                label=label,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.4,
                s=55,
            )

        plt.title(f"KMeans (k={k})")
        plt.xlabel("SVD Component 1")
        plt.ylabel("SVD Component 2")
        plt.grid(True, alpha=0.25)
        plt.legend(
            title="Clusters",
            prop=legend_prop,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            borderaxespad=0,
        )
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close()

    def plot_wordclouds(
        self,
        tokenized_docs: List[List[str]],
        font_path: str,
        top_n: int = 12,
        output_dir: Optional[Path] = None,
        show: bool = True,
    ) -> None:
        """Generate a Word Cloud for each cluster using the given Thai font."""
        df_idx = pd.DataFrame({"tokens": tokenized_docs, "cluster": self.labels})
        for c in sorted(df_idx["cluster"].unique()):
            tokens = list(chain.from_iterable(df_idx[df_idx["cluster"] == c]["tokens"]))
            freq = dict(Counter(tokens).most_common(top_n))
            if not freq:
                continue

            wc = WordCloud(
                font_path=font_path,
                width=800,
                height=400,
                background_color="white",
            ).generate_from_frequencies(freq)

            plt.figure(figsize=(10, 5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"Cluster {c} Top {top_n} Words")

            if output_dir:
                plt.savefig(
                    output_dir / f"wordcloud_cluster_{c}.png",
                    dpi=150,
                    bbox_inches="tight",
                )
            if show:
                plt.show()
            else:
                plt.close()


def find_thai_font(user_font: Optional[str]) -> Optional[str]:
    """Return a valid Thai font path from user input or common OS locations."""
    if user_font:
        return user_font if os.path.isfile(user_font) else None

    candidates = [
        "ChulaCharasNewReg.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
        "/usr/share/fonts/truetype/tlwg/Loma.ttf",
        "/usr/share/fonts/truetype/tlwg/Waree.ttf",
        "/System/Library/Fonts/Supplemental/Thonburi.ttc",
        "C:/Windows/Fonts/LeelawUI.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thai Text Clustering with TF-IDF and K-Means"
    )
    parser.add_argument("--input", default="data.csv", help="Path to input CSV file")
    parser.add_argument("--column", default="news", help="Text column name in CSV")
    parser.add_argument("--k", type=int, default=5, help="Number of clusters")
    parser.add_argument("--k-min", type=int, default=2, help="Min k for evaluation")
    parser.add_argument("--k-max", type=int, default=10, help="Max k for evaluation")
    parser.add_argument("--min-df", type=int, default=10, help="TF-IDF min_df")
    parser.add_argument("--max-df", type=float, default=0.25, help="TF-IDF max_df")
    parser.add_argument(
        "--top-terms", type=int, default=10, help="Top terms to display per cluster"
    )
    parser.add_argument(
        "--samples", type=int, default=3, help="Sample docs to display per cluster"
    )
    parser.add_argument(
        "--font", default=None, help="Path to a Thai .ttf/.ttc font for word clouds"
    )
    parser.add_argument(
        "--output-dir", default="outputs", help="Directory to save plots and CSV"
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots to files without opening interactive windows",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    show = not args.no_show

    # 1. Read CSV
    df = pd.read_csv(args.input)
    if args.column not in df.columns:
        raise ValueError(
            f"Column '{args.column}' not found in {args.input}. "
            f"Available columns: {list(df.columns)}"
        )
    docs = df[args.column].fillna("").astype(str).tolist()
    print(f"Loaded {len(docs)} documents from {args.input} (column: '{args.column}')")

    # 2. Build pipeline
    pipeline = ThaiTextClustering(
        max_df=args.max_df,
        min_df=args.min_df,
        stopwords_extra=DEFAULT_EXTRA_STOPWORDS,
    )

    # 3. TF-IDF vectorization
    X, tokenized = pipeline.fit_transform(docs)
    print(f"TF-IDF matrix shape: {X.shape[0]} x {X.shape[1]}")

    # 4. Evaluate candidate k values
    ks, inertias, sils = pipeline.find_best_k(range(args.k_min, args.k_max + 1))
    pipeline.plot_elbow_silhouette(
        ks,
        inertias,
        sils,
        save_path=output_dir / "elbow_silhouette.png",
        show=show,
    )

    # 5. Fit K-Means with chosen k
    labels = pipeline.fit_kmeans(args.k)
    if args.k > 1 and args.k < X.shape[0]:
        sil = silhouette_score(X, labels)
        print(f"Silhouette score (k={args.k}): {sil:.4f}")

    # 6. Cluster summary
    print("\n=== Cluster Summary ===")
    print(pipeline.summarize_clusters(docs))

    # 7. Top terms per cluster
    top_terms = pipeline.top_terms_per_cluster(args.top_terms)
    print(f"\n=== Top {args.top_terms} Terms per Cluster ===")
    for c, terms in top_terms.items():
        print(f"Cluster {c}: {', '.join(terms)}")

    # 8. Sample documents per cluster
    print("\n=== Sample Documents per Cluster ===")
    pipeline.sample_docs(docs, n_samples=args.samples)

    # 9. Save clustered CSV
    result_df = df.copy()
    result_df["cluster"] = labels
    result_csv = output_dir / "clustered_results.csv"
    result_df.to_csv(result_csv, index=False, encoding="utf-8-sig")
    print(f"Saved clustered results to {result_csv}")

    # 10. Visualizations
    font_path = find_thai_font(args.font)
    pipeline.plot_2d_scatter(
        top_terms=top_terms,
        font_path=font_path,
        save_path=output_dir / "clusters_2d.png",
        show=show,
    )

    if font_path:
        print(f"Generating word clouds with font: {font_path}")
        pipeline.plot_wordclouds(
            tokenized,
            font_path=font_path,
            output_dir=output_dir,
            show=show,
        )
    else:
        print(
            "Skipping word clouds: no Thai font found. "
            "Pass --font path/to/ThaiFont.ttf to enable them."
        )


if __name__ == "__main__":
    main()

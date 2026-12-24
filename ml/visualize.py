"""Generate Seaborn clinical trend and diagnostic charts for all datasets and models."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.datasets import DISEASE_IDS, load_dataset  # noqa: E402
from ml.train import ALGORITHMS, ARTIFACTS_DIR, RANDOM_STATE  # noqa: E402

DEFAULT_CHARTS_DIR = Path(__file__).resolve().parents[1] / "client" / "public" / "charts"

HEALTHY_COLOR = "#0066cc"
RISK_COLOR = "#ea2261"
MODEL_COLORS = {
    "svm": "#5856d6",
    "logistic_regression": "#0066cc",
    "random_forest": "#34c759",
    "xgboost": "#ea2261",
}
MODEL_LABELS = {
    "svm": "SVM (RBF)",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def _configure_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.edgecolor": "#e0e0e0",
            "axes.linewidth": 0.8,
            "grid.color": "#f0f0f0",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "text.color": "#1d1d1f",
            "axes.labelcolor": "#1d1d1f",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        },
    )


def _top_correlated_features(X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
    corrs = X.apply(lambda col: abs(col.corr(y))).fillna(0.0)
    return list(corrs.sort_values(ascending=False).head(k).index)


def _plot_kde_drivers(
    disease_id: str,
    title: str,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
) -> None:
    top4 = _top_correlated_features(X, y, 4)
    df = X[top4].copy()
    df["Outcome"] = y.map({0: "Healthy", 1: "Disease Risk"})

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=160)
    palette = {"Healthy": HEALTHY_COLOR, "Disease Risk": RISK_COLOR}

    for ax, col in zip(axes.flat, top4):
        sns.kdeplot(
            data=df,
            x=col,
            hue="Outcome",
            palette=palette,
            fill=True,
            common_norm=False,
            alpha=0.28,
            linewidth=2.0,
            ax=ax,
        )
        ax.set_title(col.replace("_", " ").title(), fontsize=11, fontweight="semibold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Density", fontsize=9)
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        f"{title} — Top 4 Feature Distributions (Overlap vs. Separation)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_2d_contour(
    disease_id: str,
    title: str,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
) -> None:
    top2 = _top_correlated_features(X, y, 2)
    df = X[top2].dropna().copy()
    df["Outcome"] = y.loc[df.index].map({0: "Healthy", 1: "Disease Risk"})
    palette = {"Healthy": HEALTHY_COLOR, "Disease Risk": RISK_COLOR}

    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=160)
    sns.kdeplot(
        data=df,
        x=top2[0],
        y=top2[1],
        hue="Outcome",
        palette=palette,
        fill=True,
        levels=5,
        alpha=0.24,
        thresh=0.1,
        ax=ax,
    )
    sns.scatterplot(
        data=df,
        x=top2[0],
        y=top2[1],
        hue="Outcome",
        palette=palette,
        alpha=0.7,
        s=34,
        edgecolor="white",
        linewidth=0.5,
        legend=False,
        ax=ax,
    )
    ax.set_title(
        f"{title} — 2D Risk Density Contours ({top2[0].replace('_', ' ').title()} vs. {top2[1].replace('_', ' ').title()})",
        fontsize=11.5,
        fontweight="semibold",
        pad=10,
    )
    ax.set_xlabel(top2[0].replace("_", " ").title(), fontsize=10)
    ax.set_ylabel(top2[1].replace("_", " ").title(), fontsize=10)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_correlation_heatmap(
    disease_id: str,
    title: str,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
) -> None:
    cols = list(X.columns)
    if len(cols) > 10:
        cols = _top_correlated_features(X, y, 10)
    df = X[cols].copy()
    df["risk_target"] = y
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=160)
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.78},
        ax=ax,
    )
    ax.set_title(
        f"{title} — Feature & Risk Correlation Matrix",
        fontsize=12,
        fontweight="semibold",
        pad=12,
    )
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_roc_pr_curves(
    disease_id: str,
    title: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    models_dir: Path,
    out_path: Path,
) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=160)

    roc_rows = []
    pr_rows = []
    for algo in ALGORITHMS:
        pipe = joblib.load(models_dir / disease_id / f"{algo}.joblib")
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)

        label_roc = f"{MODEL_LABELS[algo]} (AUC={auc:.3f})"
        label_pr = f"{MODEL_LABELS[algo]} (AP={ap:.3f})"

        for f_val, t_val in zip(fpr, tpr):
            roc_rows.append({"FPR": f_val, "TPR": t_val, "Model": label_roc, "algo": algo})
        for r_val, p_val in zip(rec, prec):
            pr_rows.append({"Recall": r_val, "Precision": p_val, "Model": label_pr, "algo": algo})

    roc_df = pd.DataFrame(roc_rows)
    pr_df = pd.DataFrame(pr_rows)
    roc_palette = {
        row["Model"]: MODEL_COLORS[row["algo"]]
        for row in roc_df[["Model", "algo"]].drop_duplicates().to_dict("records")
    }
    pr_palette = {
        row["Model"]: MODEL_COLORS[row["algo"]]
        for row in pr_df[["Model", "algo"]].drop_duplicates().to_dict("records")
    }

    sns.lineplot(data=roc_df, x="FPR", y="TPR", hue="Model", palette=roc_palette, linewidth=2.1, ax=ax_roc)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#b0b0b5", linewidth=1.2)
    ax_roc.set_title("ROC Curve (Sensitivity vs. 1 - Specificity)", fontsize=11, fontweight="semibold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=9.5)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=9.5)
    ax_roc.legend(loc="lower right", fontsize=8, frameon=True)
    sns.despine(ax=ax_roc, top=True, right=True)

    sns.lineplot(data=pr_df, x="Recall", y="Precision", hue="Model", palette=pr_palette, linewidth=2.1, ax=ax_pr)
    ax_pr.set_title("Precision-Recall Curve (Positive Risk Focus)", fontsize=11, fontweight="semibold")
    ax_pr.set_xlabel("Recall", fontsize=9.5)
    ax_pr.set_ylabel("Precision", fontsize=9.5)
    ax_pr.legend(loc="lower left", fontsize=8, frameon=True)
    sns.despine(ax=ax_pr, top=True, right=True)

    fig.suptitle(f"{title} — 4-Model Diagnostic Curves (Held-Out Test Set)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_box_swarm(
    disease_id: str,
    title: str,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
) -> None:
    top4 = _top_correlated_features(X, y, 4)
    df = X[top4].copy()
    df["Outcome"] = y.map({0: "Healthy", 1: "Disease Risk"})
    palette = {"Healthy": HEALTHY_COLOR, "Disease Risk": RISK_COLOR}

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=160)
    for ax, col in zip(axes.flat, top4):
        sns.boxplot(
            data=df,
            x="Outcome",
            y=col,
            hue="Outcome",
            palette=palette,
            width=0.45,
            fliersize=0,
            boxprops={"alpha": 0.28},
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="Outcome",
            y=col,
            hue="Outcome",
            palette=palette,
            alpha=0.55,
            size=3.2,
            jitter=0.22,
            legend=False,
            ax=ax,
        )
        ax.set_title(col.replace("_", " ").title(), fontsize=11, fontweight="semibold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        f"{title} — Median, IQR & Patient Outlier Spread (Box + Strip Plot)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_violin_split(
    disease_id: str,
    title: str,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
) -> None:
    top4 = _top_correlated_features(X, y, 4)
    df = X[top4].copy()
    df["Outcome"] = y.map({0: "Healthy", 1: "Disease Risk"})
    palette = {"Healthy": HEALTHY_COLOR, "Disease Risk": RISK_COLOR}

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=160)
    for ax, col in zip(axes.flat, top4):
        sns.violinplot(
            data=df,
            x="Outcome",
            y=col,
            hue="Outcome",
            palette=palette,
            inner="quart",
            alpha=0.45,
            linewidth=1.3,
            legend=False,
            ax=ax,
        )
        ax.set_title(col.replace("_", " ").title(), fontsize=11, fontweight="semibold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        f"{title} — Full Distribution Shape & Quartiles (Violin Plot)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_charts(
    charts_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, list[Path]]:
    """Generate all Seaborn analytical charts for all 3 datasets."""
    _configure_theme()
    out_dir = charts_dir or DEFAULT_CHARTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = (artifacts_dir or ARTIFACTS_DIR) / "models"

    generated: dict[str, list[Path]] = {}
    for disease_id in DISEASE_IDS:
        bundle = load_dataset(disease_id)
        _, X_test, _, y_test = train_test_split(
            bundle.X,
            bundle.y,
            test_size=0.2,
            stratify=bundle.y,
            random_state=RANDOM_STATE,
        )

        kde_path = out_dir / f"{disease_id}_kde_drivers.png"
        contour_path = out_dir / f"{disease_id}_2d_contour.png"
        heatmap_path = out_dir / f"{disease_id}_correlation_heatmap.png"
        roc_pr_path = out_dir / f"{disease_id}_roc_pr_curves.png"
        box_swarm_path = out_dir / f"{disease_id}_box_swarm.png"
        violin_path = out_dir / f"{disease_id}_violin_split.png"

        _plot_kde_drivers(disease_id, bundle.name, bundle.X, bundle.y, kde_path)
        _plot_2d_contour(disease_id, bundle.name, bundle.X, bundle.y, contour_path)
        _plot_correlation_heatmap(disease_id, bundle.name, bundle.X, bundle.y, heatmap_path)
        _plot_roc_pr_curves(disease_id, bundle.name, X_test, y_test, models_dir, roc_pr_path)
        _plot_box_swarm(disease_id, bundle.name, bundle.X, bundle.y, box_swarm_path)
        _plot_violin_split(disease_id, bundle.name, bundle.X, bundle.y, violin_path)

        generated[disease_id] = [
            kde_path,
            contour_path,
            heatmap_path,
            roc_pr_path,
            box_swarm_path,
            violin_path,
        ]

    return generated


if __name__ == "__main__":
    outputs = generate_all_charts()
    for did, paths in outputs.items():
        print(f"{did}: generated {len(paths)} Seaborn charts")

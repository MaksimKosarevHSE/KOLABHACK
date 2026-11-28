"""Serialization, diagnostic plots, and human-readable reports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _plot_outputs(out: Path, comparison: pd.DataFrame, stability: pd.DataFrame,
                  profiles: pd.DataFrame, category_profiles: pd.DataFrame) -> None:
    if not profiles.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        names = profiles.get("segment_name", profiles["segment_id"].astype(str)).astype(str)
        ax.bar(names, profiles["users_count"])
        ax.set_ylabel("Клиентов")
        ax.set_title("Размеры сегментов")
        ax.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        fig.savefig(out / "segment_sizes.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        metric = "avg_monthly_spend" if "avg_monthly_spend" in profiles else "mean_monthly_spend"
        ax.bar(names, profiles[metric])
        ax.set_ylabel("Руб./месяц")
        ax.set_title("Средний оборот по сегментам, 2024")
        ax.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        fig.savefig(out / "segment_profiles.png", dpi=150)
        plt.close(fig)

    if not comparison.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, sub in comparison.groupby("configuration") if "configuration" in comparison else [("config", comparison)]:
            sub = sub.loc[sub["k"] > 1]
            ax.plot(sub["k"], sub["silhouette"], marker="o", label=str(label))
        ax.set_xlabel("k")
        ax.set_ylabel("Silhouette")
        ax.set_title("Сравнение числа кластеров")
        if "configuration" in comparison:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "k_selection.png", dpi=150)
        plt.close(fig)

        if {"candidate", "inertia", "k"}.issubset(comparison.columns):
            groups = list(comparison.groupby("candidate", sort=False))
            fig, axes = plt.subplots(len(groups), 1, figsize=(9, 2.6 * len(groups)), squeeze=False)
            for ax, (candidate, group) in zip(axes[:, 0], groups):
                group = group.sort_values("k")
                baseline = float(group.loc[group["k"] == 1, "inertia"].iloc[0])
                ax.plot(group["k"], group["inertia"] / baseline, marker="o", markersize=3)
                ax.set_title(str(candidate))
                ax.set_ylabel("Инерция / k=1")
                ax.set_xticks(group["k"])
                ax.grid(alpha=0.25)
            axes[-1, 0].set_xlabel("k")
            fig.suptitle("Метод локтя на нормализованных признаках")
            fig.tight_layout()
            fig.savefig(out / "elbow_inertia.png", dpi=150)
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    if not stability.empty:
        metric = "resample_ari" if "resample_ari" in stability else next((c for c in stability if "ari" in c), None)
        if metric:
            x = np.arange(len(stability))
            ax.bar(x, stability[metric].fillna(0))
            ax.set_xticks(x[::max(1, len(x) // 15)])
            ax.set_xticklabels([str(i) for i in x[::max(1, len(x) // 15)]])
    ax.set_ylabel("ARI")
    ax.set_title("Устойчивость сегментации")
    fig.tight_layout()
    fig.savefig(out / "stability.png", dpi=150)
    plt.close(fig)


def _make_report(out: Path, selected: dict, comparison: pd.DataFrame,
                 profiles: pd.DataFrame, quality: dict, metrics: dict) -> None:
    lines = ["# Сегментация клиентов по покупкам 2024 года", "",
             "Источники: `users.parquet`, `transactions.parquet`, `categories.parquet`. "
             "Признаки и все параметры модели оценены только по операциям "
             "`2024-01-01 <= ts < 2025-01-01`.", "",
             "## Выбранная модель", "", "```json", json.dumps(_jsonable(selected), ensure_ascii=False, indent=2), "```", "",
             "Правило выбора: сначала минимальный размер и устойчивость, затем геометрическое "
             "качество; при близких результатах предпочтение меньшему k. "
             "Малый сегмент может быть полезен, но его оценки менее устойчивы.", "",
             "## Профили", ""]
    if not profiles.empty:
        cols = [c for c in ["segment_id", "segment_name", "users_count", "avg_monthly_spend", "median_monthly_spend", "avg_transaction_count", "avg_check"] if c in profiles]
        lines.append("```text")
        lines.append(profiles[cols].to_string(index=False) if cols else profiles.to_string(index=False))
        lines.append("```")
    lines += ["", "## Качество данных", "", "```json", json.dumps(_jsonable(quality), ensure_ascii=False, indent=2), "```", "",
              "## Ограничения", "", "Профиль users может быть актуален после 2024 года; он служит только для описания сегментов. "
              "Отклик на кэшбэк и прибыль здесь не оценены. Для будущего модуля выбора предложений "
              "сохранены `customer_segments.parquet` и `baseline_user_category_2024.parquet`. "
              "Один набор условий предложения должен назначаться на сегмент на весь октябрь–декабрь 2025 года.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")



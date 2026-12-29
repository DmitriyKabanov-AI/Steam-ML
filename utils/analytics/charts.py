"""One portable set of chart series for Jupyter, PNG, CSV and ECharts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.common import ART, ROOT

from .core import Record, split
from .source import is_demo, load, read, settings, work


def chart(
    key: str, task: str, view: str, title: str, x: str, y: str, kind: str, series: Record, **extra: Any
) -> Record:
    return dict(
        id=key,
        task=task,
        view=view,
        title=title,
        x=x,
        y=y,
        kind=kind,
        series=[dict(name=k, points=v) for k, v in series.items() if v],
        **extra,
    )


def histogram(data: Any, bins: int) -> list:
    counts, edges = np.histogram(data, bins=bins)
    return [[float(x), int(n)] for x, n in zip((edges[1:] + edges[:-1]) / 2, counts)]


def training_metrics(task: str) -> Record:
    path = (
        work() / f"{task}_metrics.json"
        if is_demo()
        else ART / "training" / f"{'genres' if task=='genre' else task}_metrics.json"
    )
    return read(path)


def originals(step: str, models: Record | None = None) -> list[Record]:
    if step in ("00", "01"):
        p = read(work() / "profile.json")
        if step == "00":
            return [
                chart(
                    "source_rows",
                    "market",
                    "quality",
                    "Строки по источникам",
                    "Источник",
                    "Строк",
                    "bar",
                    {
                        "Объём": [["Каталог", p["games"]["rows"]]]
                        + [[v["identity"]["member"], v["rows"]] for v in p["members"]]
                    },
                )
            ]
        return [
            chart(
                "years_" + str(i),
                "market",
                "quality",
                "Parsed creation year: " + m["identity"]["member"],
                "Год",
                "Отзывов",
                "bar",
                {"Отзывы": [[k, v] for k, v in sorted(m["years"].items())]},
            )
            for i, m in enumerate(p["members"])
            if m.get("years")
        ]
    if step == "02":
        df, _ = load()
        c = settings()
        tr, _, _ = split(df, c["train_end"], c["valid_end"])
        return [
            chart(
                "review_hist",
                "hit",
                "quality",
                "Train log10(review count + 1)",
                "log10(отзывы + 1)",
                "Игр",
                "hist",
                {"Train": histogram(np.log10(1 + tr.n_reviews), 35)},
            ),
            chart(
                "wilson_hist",
                "rating",
                "quality",
                "Train Wilson rating",
                "Рейтинг Вилсона",
                "Игр",
                "hist",
                {"Train": histogram(tr.rating.dropna(), 25)},
            ),
        ]
    if step == "03":
        m = models or training_metrics("genre")
        return [
            chart(
                "genres_f1",
                "genre",
                "models",
                "Test F1 by genre",
                "Жанр",
                "F1",
                "horizontal",
                {
                    k: [[g, v] for g, v in sorted(x["per_genre_f1"].items())]
                    for k, x in m.items()
                    if "per_genre_f1" in x
                },
            )
        ]
    if step == "04":
        if models is not None:
            dist = models["hit_distribution"]
        elif not is_demo():
            dist = training_metrics("hit")["hit_distribution"]
        else:
            dist = distribution(load()[0])
        return [
            chart(
                "hit_prevalence",
                "hit",
                "quality",
                "Training hit prevalence by minimum reviews",
                "Минимум отзывов",
                "Доля хитов",
                "bar",
                {"Train": [[k, v] for k, v in dist["threshold_sensitivity"].items()]},
            )
        ]
    if step == "05":
        m = models or training_metrics("rating")
        return [
            chart(
                "rating_error",
                "rating",
                "models",
                "Test error (lower is better)",
                "Модель",
                "Ошибка рейтинга",
                "bar",
                {
                    key.upper(): [[k, v[key]] for k, v in m.items() if k.startswith("rating_") and key in v]
                    for key in ("mae", "rmse")
                },
            )
        ]
    return []


def distribution(df: pd.DataFrame) -> Record:
    c = settings()
    tr, _, _ = split(df, c["train_end"], c["valid_end"])
    return dict(
        train_prevalence=float(tr.hit.mean()),
        threshold_sensitivity={
            str(k): float(
                (
                    (tr.n_reviews >= k)
                    & (tr.n_positive / tr.n_reviews.clip(lower=1) >= c["hit_min_positive"])
                ).mean()
            )
            for k in sorted({100, c["hit_min_reviews"], 500, 1000})
        },
    )


def specifications(run: Record) -> list[Record]:
    m = run["models"]
    result = []
    for step in ("00", "01", "02", "03", "04", "05"):
        result.extend(originals(step, m))

    def add(*args: Any, **kw: Any) -> None:
        item = chart(*args, **kw)
        if item["series"]:
            result.append(item)

    hit = m["hit_calibrated"]
    for key, title, x, y in [
        ("roc_curve", "ROC-кривая", "Доля ложных срабатываний", "Полнота"),
        ("pr_curve", "Precision и Recall", "Полнота", "Точность"),
        ("calibration_curve", "Калибровка вероятностей", "Прогноз", "Доля хитов"),
    ]:
        lines = {k: v[key] for k, v in m.items() if k.startswith("hit_") and key in v}
        if key != "pr_curve" and lines:
            lines["Случайная модель" if key == "roc_curve" else "Идеал"] = [[0, 0], [1, 1]]
        add(key, "hit", "models", title, x, y, "line", lines)
    add(
        "confusion",
        "hit",
        "models",
        "Матрица ошибок · CatBoost после калибровки",
        "Прогноз",
        "Факт",
        "heatmap",
        {"Игр": [[j, i, n] for i, row in enumerate(hit["confusion_matrix"]) for j, n in enumerate(row)]},
    )
    if "cost_curve" in hit:
        add(
            "threshold_cost",
            "hit",
            "cost",
            "Стоимость ошибок на валидации",
            "Порог вероятности",
            "Условные единицы",
            "line",
            {"CatBoost · calibrated": hit["cost_curve"]},
            optimum=[hit["threshold"], hit["validation_cost"]],
        )
        add(
            "business",
            "hit",
            "cost",
            "Стоимость ошибок на test",
            "Модель",
            "Условные единицы",
            "bar",
            {"Затраты": [[k, v["cost"]] for k, v in m.items() if "cost" in v]},
        )
    add(
        "prediction",
        "rating",
        "models",
        "Факт и прогноз рейтинга",
        "Факт",
        "Прогноз",
        "scatter",
        {"CatBoost": m["rating_model"]["actual_vs_predicted"]},
    )
    for task, key, field in [
        ("hit", "hit_calibrated", "pr_auc"),
        ("rating", "rating_model", "mae"),
        ("genre", "genre_tfidf", "micro_f1"),
    ]:
        by_name = {
            name: [
                [f["test_start"][:4], f["metrics"][name][field]]
                for f in run["backtest"]["folds"]
                if f.get("metrics", {}).get(name, {}).get(field) is not None
            ]
            for name in run["backtest"]["summary"]
            if name.startswith(task + "_")
        }
        add(
            "fold_" + task,
            task,
            "folds",
            "Проверка по годам · " + field,
            "Год выпуска",
            field,
            "time",
            by_name,
        )
        if task == "genre":
            continue
        model = m[key]
        for group, values in [("Все игры", model["feature_importance"])] + [
            (g, r["values"]) for g, r in model["segments"].items()
        ]:
            ordered = sorted(values.items(), key=lambda pair: -pair[1])[:15]
            suffix = "" if group == "Все игры" else "_" + str(len(result))
            add(
                "shap_" + task + suffix,
                task,
                "features",
                "Важность признаков · " + group,
                "Признак",
                "Средний |SHAP|, " + ("логит" if task == "hit" else "рейтинг"),
                "horizontal",
                {"CatBoost": [[k, v] for k, v in ordered]},
                segment=group,
            )
        add(
            "time_" + task,
            task,
            "forecast",
            "Прогноз и факт по месяцам выпуска",
            "Месяц",
            "Доля хитов" if task == "hit" else "Рейтинг Вилсона",
            "time",
            {
                label: [[row["month"], row[col]] for row in run["timeline"][task]]
                for label, col in [("Прогноз", "forecast"), ("Факт", "actual")]
            },
        )
    add(
        "drift",
        "shared",
        "features",
        "Сдвиг распределений · PSI",
        "Признак",
        "PSI",
        "horizontal",
        {"PSI": [[r["feature"], r["psi"]] for r in run["drift"]]},
    )
    add(
        "missing",
        "shared",
        "quality",
        "Доля пропусков в признаках",
        "Признак",
        "Пропуски, %",
        "horizontal",
        {
            part: [[r["feature"], 100 * r[part + "_missing"]] for r in run["drift"]]
            for part in ("train", "test")
        },
    )
    add(
        "ranking",
        "retrieval",
        "models",
        "Качество поиска при K = " + str(run["research"]["k"]),
        "Метрика",
        "Доля",
        "bar",
        {
            name: [[k, v] for k, v in row.items()]
            for name, row in m.items()
            if name.startswith("retrieval_")
        },
    )
    add(
        "clusters",
        "clustering",
        "models",
        "Размеры сегментов на test",
        "Сегмент",
        "Игр",
        "bar",
        {"K-Means": [[str(i + 1), v] for i, v in enumerate(run["research"].get("segments", []))]},
    )
    add(
        "market_trend",
        "market",
        "models",
        "Релизы и хиты в выборке",
        "Год выпуска",
        "Игр",
        "time",
        {
            label: [[str(v["year"]), v[col]] for v in run["market"]]
            for label, col in [("Релизы", "releases"), ("Хиты", "hits")]
        },
    )
    return result


def render(spec: Record, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import textwrap

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    theme = read(ROOT / "frontend/src/pages/ml/analysis/theme.json")["light"]
    palette = [theme["series-" + str(n)] for n in range(1, 5)]
    kind = spec["kind"]
    series = spec["series"]
    first = series[0]["points"]
    n = len(first)
    horizontal = kind == "horizontal"
    fig, ax = plt.subplots(
        figsize=(10, max(4.6, 0.33 * n + 1.9) if horizontal else 5.2), layout="constrained"
    )
    fig.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color=theme["line"], lw=0.7)
    ax.spines[["right", "top", "left", "bottom"]].set_visible(False)
    ax.tick_params(colors=theme["muted"], length=0, pad=6)
    if kind == "heatmap":
        a = np.zeros((2, 2))
        for x, y, value in first:
            a[y, x] = value
        ax.imshow(
            a, cmap=LinearSegmentedColormap.from_list("radar", [theme["surface-2"], palette[0]]), vmin=0
        )
        ax.set_xticks([0, 1], ["Не хит", "Хит"])
        ax.set_yticks([0, 1], ["Не хит", "Хит"])
        ax.grid(False)
        for x, y, value in first:
            ax.text(x, y, str(value), ha="center", va="center", fontsize=15, color=theme["ink"])
    else:
        for i, s in enumerate(series):
            x, y = zip(*s["points"])
            opts: dict[str, Any] = dict(color=palette[i % 4], label=s["name"])
            if kind in ("bar", "horizontal", "hist"):
                width = 0.8 / len(series)
                pos = np.arange(len(x)) + width * (i - (len(series) - 1) / 2)
                labels = [textwrap.fill(str(v).replace("_", " "), 22) for v in x]
                if horizontal:
                    ax.barh(pos, y, height=width, **opts)
                    ax.set_yticks(range(len(x)), labels, fontsize=9)
                elif kind == "hist":
                    ax.bar(x, y, width=(x[1] - x[0]) * 0.94, **opts)
                else:
                    ax.bar(pos, y, width=width, **opts)
                    every = max(1, len(x) // 10)
                    ax.set_xticks(
                        np.arange(len(x))[::every],
                        labels[::every],
                        rotation=20 if len(x) > 5 else 0,
                        fontsize=9,
                    )
            elif kind == "scatter":
                ax.scatter(x, y, alpha=0.55, s=13, color=opts["color"], label=opts["label"])
            else:
                ax.plot(x, y, marker="o" if len(x) < 18 else None, markersize=3, lw=2, **opts)
                if kind == "time":
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        if horizontal:
            ax.invert_yaxis()
        if "optimum" in spec:
            x_best, y_best = spec["optimum"]
            ax.scatter(x_best, y_best, s=75, color=palette[1], label="Оптимум", zorder=4)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19 if not horizontal else -0.065),
            frameon=False,
            ncol=3,
            fontsize=9,
        )
    ax.set_title(
        textwrap.fill(spec["title"], 64),
        loc="left",
        pad=17,
        color=theme["ink"],
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel(spec["y"] if horizontal else spec["x"], labelpad=9)
    ax.set_ylabel(spec["x"] if horizontal else spec["y"], labelpad=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=120,
        metadata={"Title": spec["title"], "Description": "synthetic" if is_demo() else "project"},
    )
    plt.close(fig)

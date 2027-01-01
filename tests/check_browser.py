"""Chromium check. Intercept only local test responses, including the ClickHouse contract."""

import json
import os
import zipfile
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from scripts.api import app, snapshot
from scripts.analytics import is_demo, load, output, put
from scripts.common import ROOT


def check():
    if not is_demo():
        raise ValueError("Run the browser test in synthetic mode")
    run = snapshot()
    df, _ = load()
    active = {k: v for k, v in run["models"].items() if not k.startswith(("retrieval_", "clustering_"))}
    active["splits"] = run["splits"]
    g = df.assign(genre=df.genres.str.split(", "), year=df.release_date.dt.year).explode("genre")
    genres = (
        g.groupby(["genre", "year"])
        .agg(releases=("app_id", "size"), rating=("rating", "mean"))
        .reset_index()
    )
    market = dict(
        annual=run["market"],
        genres=genres.to_dict("records"),
        saturation=genres[genres.year == genres.year.max()].to_dict("records"),
        developers=[],
    )
    with TestClient(app) as api, sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            executable_path=os.getenv("RADAR_CHROMIUM") or shutil.which("chromium"),
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        page = browser.new_page(
            viewport={"width": 1440, "height": 1000}, reduced_motion="reduce", accept_downloads=True
        )
        page.set_default_timeout(7000)
        errors = []
        charts = set()
        tested = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        state = {"mode": "full"}

        def intercept(route):
            uri = urlsplit(route.request.url)
            path = uri.path
            if path == "/dashboard/metrics":
                return route.fulfill(json={"metrics": active, "shap": {}})
            if path == "/dashboard/search-index":
                return route.fulfill(json={"annual": [{"year": r["year"], "games": r["releases"]} for r in run["market"]]})
            if path == "/dashboard/market":
                return route.fulfill(json=market)
            if path in {"/dashboard/overview", "/dashboard/model-data-context"}:
                return route.fulfill(json={})
            if path.startswith("/dashboard/shap/"):
                return route.fulfill(
                    path=output() / "notebooks/after" / ("shap_" + path.split("/")[-1] + ".png")
                )
            if path.startswith("/assets/") or path == "/":
                return route.fulfill(
                    path=ROOT / "frontend/dist" / ("index.html" if path == "/" else path[1:])
                )
            if path == "/api/v1/metrics" and state["mode"] == "stale":
                return route.fulfill(status=409, json={"detail": "Пересчитайте аналитику."})
            if path == "/api/v1/metrics" and state["mode"] == "unlabelled":
                data = {**run, "models": {k: v for k, v in run["models"].items() if not k.startswith("retrieval_")},
                        "research": {**run["research"], "query_count": 0},
                        "charts": [c for c in run["charts"] if c["id"] != "ranking"]}
                return route.fulfill(json=data)
            if path.startswith("/api/v1/") or path == "/health":
                r = api.get(path + ("?" + uri.query if uri.query else ""))
                return route.fulfill(status=r.status_code, content_type="application/json", body=r.content)
            if path == "/favicon.ico":
                return route.fulfill(status=204, body="")
            return route.fulfill(status=404, body="")

        page.route("**/*", intercept)
        page.goto("http://radar.test/#/ml")
        page.locator(".ml-analytics-tabs .ml-badge").first.wait_for()
        assert page.locator(".ml-analytics-tabs b").all_text_contents() == [
            "Успешность релиза",
            "Рейтинг игры",
            "Жанры по описанию",
            "Семантический поиск",
            "Сегменты игр",
            "Обзор рынка",
        ]
        page.locator("[data-chart=pr_curve] canvas").wait_for()
        assert page.locator(".ml-analytics-tabs .ml-badge").all_text_contents() == ["Опубликовано"] * 5
        assert page.locator(".ml-tabs b").all_text_contents() == ["Аналитика", "Данные по моделям"]
        # The report action is mounted in the shared application header.
        with page.expect_download() as report:
            page.locator(".ml-topbar .ml-report-slot button").click()
        assert report.value.suggested_filename == "Report.json"
        payload = json.loads(report.value.path().read_text(encoding="utf-8"))
        assert payload["run_id"] == run["run_id"]
        assert payload["dataset_version"] == run["dataset_version"]
        page.locator("#ml-tab-data").click()
        page.locator("#slr-md-comparison").wait_for()
        assert page.locator(".slr-md-summary").count() == 5
        assert page.locator(".slr-md-table").count() == 5
        with page.expect_download() as export:
            page.get_by_role("button", name="Скачать все метрики в Excel").click()
        with zipfile.ZipFile(export.value.path()) as workbook:
            assert workbook.testzip() is None
            assert "Лучшие модели" in workbook.read("xl/workbook.xml").decode()
            assert len([name for name in workbook.namelist() if name.startswith("xl/worksheets/")]) == 6
        tested.append("model-data/exports")
        page.locator("#ml-tab-market").click()
        expected = {
            "hit": {"pr_curve", "calibration_curve", "time_hit", "threshold_cost"},
            "rating": {"prediction", "time_rating", "rating_residuals"},
            "genre": {"genres_f1", "genre_support"},
            "retrieval": {"ranking", "retrieval_coverage"},
            "clustering": {"clusters", "clusters_clustering_gmm"},
            "market": {"market_trend", "market_share"},
        }

        def verify(task):
            page.locator(f'[data-task="{task}"] [data-chart] canvas').first.wait_for()
            page.wait_for_timeout(240)
            assert not page.locator('nav[aria-label="Содержание аналитики"]').count()
            assert not page.locator(".lab-scope [role=alert]").count(), task
            actual = set(page.locator("[data-chart]").evaluate_all("(nodes) => nodes.map(n => n.dataset.chart)"))
            assert expected[task] <= actual and all(not (actual & v) for k, v in expected.items() if k != task)
            for chart in page.locator(".lab-plot .echart").all():
                assert chart.locator("canvas").count(), task
                charts.add(chart.get_attribute("aria-label"))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), task
            assert page.locator(f"#ml-analytics-tab-{task}").evaluate("""el => {
                const b = el.getBoundingClientRect(), bar = el.parentElement.getBoundingClientRect();
                return b.left >= bar.left - 1 && b.right <= bar.right + 1;
            }"""), task
            tested.append(task + "/" + str(page.viewport_size["width"]))

        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 900})
            if width == 390:
                page.evaluate("document.documentElement.dataset.theme='dark'")
            for task in expected:
                page.locator("#ml-analytics-tab-" + task).click()
                verify(task)
                if width == 1440 and task == "hit":
                    for kind in ("CSV", "PNG"):
                        with page.expect_download() as info:
                            page.locator('.lab-plot button[aria-label*="' + kind + '"]').first.click()
                        path = Path(tmp) / ("plot." + kind.lower())
                        info.value.save_as(path)
                        assert path.stat().st_size > 100
                        if kind == "PNG":
                            assert path.read_bytes().startswith(b"\x89PNG")
                    page.get_by_text("Бэктест по годам и состав выборок").click()
                    table = page.locator('[aria-label="Результаты по фолдам"]')
                    table.locator("input").fill("CatBoost")
                    assert table.locator("tbody tr").count()
                    table.locator("input").fill("")
                    table.locator("th button").first.click()
                    assert table.locator("th").first.get_attribute("aria-sort") == "ascending"
                    table.get_by_text("Далее").click()
                    assert "11" in table.locator(".lab-pager").inner_text()
                    page.locator(".lab-context select").select_option(run["run_id"])
                    page.wait_for_url("**/*run=" + run["run_id"])
                    page.locator("[data-chart=pr_curve]").wait_for()
                    page.locator(".lab-context select").select_option("")
                    page.locator("[data-chart=pr_curve]").wait_for()
                if width == 1440 and task == "rating":
                    page.locator(".lab-tools label select").first.select_option(index=1)
                    assert not page.locator("[data-chart=shap_rating]").count()
        page.goto("http://radar.test/#/ml?tab=hit&view=cost&run=bad")
        page.get_by_text("Расчёт не найден", exact=False).first.wait_for()
        assert not page.locator(".ml-verdict").count()
        page.get_by_role("button", name="Открыть последний расчёт").click()
        page.locator("[data-chart=threshold_cost]").wait_for()
        tested.append("invalid-run/recover")
        state["mode"] = "unlabelled"
        page.locator("#ml-analytics-tab-retrieval").click()
        page.reload()
        page.get_by_text("RADAR_QRELS", exact=False).first.wait_for()
        page.locator("[data-chart=retrieval_coverage]").wait_for()
        assert not page.locator("[data-chart=ranking]").count()
        tested.append("unlabelled")
        state["mode"] = "stale"
        page.locator("#ml-analytics-tab-market").click()
        page.reload()
        page.locator("#ml-mk-releases").wait_for()
        page.locator("#ml-analytics-tab-retrieval").click()
        page.locator("[data-chart=search_index] canvas").wait_for()
        page.locator("#ml-analytics-tab-hit").click()
        page.locator(".ml-verdict").wait_for()
        assert not page.locator("[data-chart=pr_curve]").count()
        tested.append("fallback")
        page.locator("#ml-tab-data").click()
        assert page.locator(".lab-scope").count() == 0
        assert not errors, errors
        put(
            output() / "checks/browser.json",
            dict(
                chromium=browser.version,
                checks=tested,
                chart_labels=sorted(charts),
                errors=errors,
                export=["CSV", "PNG", "Report.json", "XLSX"],
                market_backend="synthetic response",
                analytics_backend="FastAPI TestClient",
            ),
        )
        print(
            "Chromium",
            browser.version,
            len(tested),
            "views,",
            len(charts),
            "chart labels, JSON, XLSX, CSV, PNG, status, filters, pagination OK",
        )
        browser.close()


if __name__ == "__main__":
    check()

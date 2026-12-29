"""Chromium check. Intercept only local test responses, including the ClickHouse contract."""

import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from scripts.api import app
from utils.analytics.api import snapshot
from utils.analytics.source import is_demo, load, output, put
from utils.common import ROOT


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

        def intercept(route):
            uri = urlsplit(route.request.url)
            path = uri.path
            if path == "/dashboard/metrics":
                return route.fulfill(json={"metrics": active, "shap": {"hit": True, "rating": True}})
            if path == "/dashboard/market":
                return route.fulfill(json=market)
            if path.startswith("/dashboard/shap/"):
                return route.fulfill(
                    path=output() / "notebooks/after" / ("shap_" + path.split("/")[-1] + ".png")
                )
            if path.startswith("/assets/") or path == "/":
                return route.fulfill(
                    path=ROOT / "frontend/dist" / ("index.html" if path == "/" else path[1:])
                )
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
        assert page.locator(".ml-analytics-tabs .ml-badge").all_text_contents() == ["Опубликовано"] * 3 + [
            "Нет отчёта",
            "Research",
        ]
        assert page.locator(".ml-tabs b").all_text_contents() == ["Аналитика", "Данные по моделям"]

        def click(text):
            page.locator(".lab-nav").get_by_role("button", name=text, exact=True).click()

        def verify(scope):
            page.wait_for_timeout(160)
            assert not page.locator(".lab-scope [role=alert]").count(), scope
            assert not page.locator(".lab-scope .loading-block").count(), scope
            for chart in page.locator(".lab-plot .echart").all():
                assert chart.locator("canvas").count(), scope
                charts.add(chart.get_attribute("aria-label"))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), scope
            tested.append(scope)

        for task in ("hit", "rating", "genre", "retrieval", "clustering", "market"):
            page.locator("#ml-analytics-tab-" + task).click()
            click("Обзор")
            if task == "market":
                page.locator("#ml-mk-releases").wait_for()
            verify(task + "/overview")
            if task == "market":
                page.locator(".ml-filters select").first.select_option("2022")
                page.locator(".ml-filters select").last.select_option("Action")
                page.reload()
                page.locator("#ml-mk-releases").wait_for()
                assert page.locator(".ml-filters select").first.input_value() == "2022"
                assert page.locator(".ml-filters select").last.input_value() == "Action"
            for label in page.locator(".lab-nav button").all_text_contents()[1:]:
                click(label)
                page.locator(".lab-context").wait_for()
                verify(task + "/" + label)
                if task == "hit" and label == "Модели и метрики":
                    page.locator(".lab-data input").fill("CatBoost")
                    assert page.locator(".lab-data tbody tr").count() == 2
                    page.locator(".lab-data input").fill("")
                    for kind in ("CSV", "PNG"):
                        with page.expect_download() as info:
                            page.locator('.lab-plot button[aria-label*="' + kind + '"]').first.click()
                        path = Path(tmp) / ("plot." + kind.lower())
                        info.value.save_as(path)
                        assert path.stat().st_size > 100
                        if kind == "PNG":
                            assert path.read_bytes().startswith(b"\x89PNG")
                    page.locator(".lab-data th button").first.click()
                    assert page.locator(".lab-data th").first.get_attribute("aria-sort") == "ascending"
                    page.locator(".lab-data th button").first.click()
                    assert page.locator(".lab-data tbody td").first.inner_text() == "3"
                    page.locator(".lab-context select").select_option(run["run_id"])
                    page.wait_for_url("**/*run=" + run["run_id"])
                    page.locator(".lab-context select").select_option("")
                    page.locator(".lab-context").wait_for()
                if task == "rating" and label == "Признаки и дрейф":
                    page.locator(".lab-tools label select").first.select_option(index=1)
                    assert "segment=" in page.url
                if task == "hit" and label == "Бэктест":
                    page.locator(".lab-pager").first.get_by_text("Далее").click()
                    assert "11" in page.locator(".lab-pager").first.inner_text()
        page.set_viewport_size({"width": 390, "height": 845})
        page.evaluate("document.documentElement.dataset.theme='dark'")
        page.locator("#ml-analytics-tab-hit").click()
        click("Стоимость ошибок")
        page.locator("[data-chart=threshold_cost]").wait_for()
        verify("mobile/dark")
        page.locator("[data-chart=threshold_cost]").scroll_into_view_if_needed()
        assert page.locator("[data-chart=threshold_cost] canvas").count()
        page.goto("http://radar.test/#/ml?tab=hit&view=cost&run=bad")
        page.get_by_text("Расчёт не найден", exact=False).first.wait_for()
        page.get_by_role("button", name="Открыть последний расчёт").click()
        page.locator("[data-chart=threshold_cost]").wait_for()
        tested.append("invalid-run/recover")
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
                export=["CSV", "PNG"],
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
            "chart labels, CSV, PNG, status, filters, pagination OK",
        )
        browser.close()


if __name__ == "__main__":
    check()

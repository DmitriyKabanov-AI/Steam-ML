# Запуск и обслуживание Steam Launch Radar

[Архитектура и API](ARCHITECTURE.md) · [Метрики и выборки](METRICS.md) · [Описание проекта](../README.md)

## Обновление действующего сервера

Сначала сохраните открытые ноутбуки и проверьте, нет ли активных задач. Engine, Jupyter и Airflow читают одну папку проекта. При обновлении файлов во время работы следующий этап может получить код другой версии.

```bash
cd /opt/Steam-ML
git status --short
docker compose ps
docker compose exec -T airflow airflow dags list-runs -d steam_incremental_update --state running
docker compose exec -T airflow airflow dags list-runs -d steam_launch_radar --state running
```

Дождитесь окончания сборов, повторных попыток и расчётов. При наличии локальных правок сохраните их перед обновлением. Старый шаблон `docs/reports/metrics.md` мог быть заменён результатом обучения. Для такого случая ниже показан переход с сохранением отчёта. Команды рассчитаны на Bash, ветку `main` и отсутствие подготовленных к коммиту изменений в этом файле.

```bash
(
  set -e
  report=docs/reports/metrics.md
  if git ls-files --error-unmatch "$report" >/dev/null 2>&1 && [ -f "$report" ] && ! git diff --quiet -- "$report"; then
    git diff --cached --quiet -- "$report"
    backup=$(mktemp)
    cp -p "$report" "$backup"
    echo "Копия отчёта $backup"
    trap 'cp -p "$backup" "$report"' EXIT
    git restore --worktree -- "$report"
  fi
  git pull --ff-only origin main
)
```

После успешного обновления примените новое окружение Compose. Для этого изменения достаточно пересоздать четыре сервиса. Тома, ClickHouse и сборку интерфейса оставьте на месте.

```bash
docker compose config --quiet
docker compose up -d --no-deps --force-recreate engine notebook api airflow
docker compose ps
docker compose exec -T engine python -m scripts.selfcheck
docker compose exec -T airflow python tests/test_airflow.py -v
docker compose exec -T airflow airflow dags list-import-errors
docker compose exec -T api curl -fsS http://127.0.0.1:8000/health
```

Проверки DAG читают определения без запуска задач. Для проверки готовности аналитики используйте `/ready` и `/api/v1/metrics`. Если поменялся только способ хранения настроек и эффективные значения остались прежними, пересчитывать данные и модели не требуется.

## Конфигурация

- Значения по умолчанию находятся в `scripts/common.py` и секции `x-env` в [docker-compose.yml](../docker-compose.yml). Compose подставляет значения из окружения и `.env`. Для самостоятельного запуска Python можно явно задать `RADAR_CONFIG` с путём к внешнему YAML. Параметры окружения имеют приоритет.
- Функция `spark_session` настраивает UTC, число секций, временные файлы и вывод прогресса. Подзадача сбора Steam использует `spark-state/airflow-tmp`, остальные сервисы по умолчанию используют `spark-state/notebook-tmp`. Размер драйвера задаёт `SPARK_DRIVER_MEMORY`. При 18g выполняйте тяжёлые этапы Spark в сервисе notebook с лимитом 24g. Engine ограничен 8g, Airflow — 4g.
- Состояние исторического прогона хранится в `spark-state/notebook-run.json`. После transform сверяется `effective_config_sha256`. Если он отсутствует или параметры поменялись, повторите подготовку в 01. Очередь Steam хранится отдельно.

## Исторический расчёт

Открывайте файлы из [models/notebooks](../models/notebooks) по порядку. Перед переходом к следующему тяжёлому этапу завершайте предыдущее ядро.

| Ноутбук | Назначение |
|---|---|
| 00_download_data | Получение исходных данных и сохранение контрольных точек |
| 01_data_preparation | Подтверждение среза, проверка источников, подготовка признаков и загрузка в ClickHouse |
| 02_model_training | Определения моделей в ячейках с тегом `steam-model`, обучение и сравнение |
| 03_evaluation_analytics | Оценка, публикация весов и индекса, расчёт шести разделов отчёта |
| 04_cleanup_datasets | Просмотр занимаемого места. Удаление выполняется отдельно, после подтверждения |

В 01 для повторного расчёта по умолчанию действует ранее подтверждённая политика. Для нового среза отключите `REUSE_SAVED_POLICY`, укажите проверенную дату `REVIEW_SNAPSHOT`, её обоснование `RADAR_CUTOFF_EVIDENCE` и границы. Обоснование можно задать в ячейке ноутбука. Если полнота отзывов не подтверждена, оставьте `COMPLETE_REVIEW_COVERAGE=false`.

## Airflow и обновление Steam

Оба DAG определены в [steam_launch_radar.py](../airflow/scripts/steam_launch_radar.py).

| DAG | Запуск | Действие |
|---|---|---|
| `steam_launch_radar` | Вручную | Девять последовательных этапов от ingest до publish. Нужны Kaggle и подтверждённая дата среза |
| `steam_incremental_update` | 1 февраля, апреля, июня, августа, октября и декабря в 02:00 UTC | Сбор отзывов за завершённые дни. Обучение и публикация выполняются отдельно |

При первом создании сбор приостановлен. Проверьте его состояние в Airflow. По умолчанию срез заканчивается предыдущим днём UTC. Параметр `force` снимает только ограничение давности в 45 дней. Параметр `full_rescan` разрешает полный сбор истории при отсутствии исходных меток. Один запуск допускает две повторные попытки с интервалом два часа.

Для проверки используйте дату каталога из журнала DAG. Например, для декабрьского среза выполните

```bash
docker compose exec -T airflow python -m scripts.sync_steam_reviews status --asof 2026-12-16
```

- Если `remaining_apps` больше нуля, продолжайте тот же сбор. Подтверждённые записи остаются в `counts.sqlite`. Недоступный ответ Steam сохраняется как неизвестное значение.
- При нулевом остатке проверьте результаты `probe` и покрытие. В модуле `scripts.sync_steam_reviews` этапы `features`, `train` и `stage` используют один и тот же `--asof`. Сверьте метрики, SHAP и размеры временных таблиц перед ручной публикацией.
- При прерванном переключении изучите `data/steam_update/<дата>/promotion.json`, резервные файлы и таблицы `*_steam_next`. До проверки сохраните рабочую папку. После публикации проверьте прогноз, поиск и витрины. Очистка кандидата требует отдельного подтверждения.
- Сохраните `data/steam_update_state/` с базовыми метками, кешем завершённых окон и датой последнего сбора. [Подробности подсчёта и повторных запросов](../README.md#api-source-and-reliability) приведены в README.

## Срез на 31 декабря 2026 года

Плановый DAG не запускается 1 января: ближайшее регулярное окно — 1 февраля 2027 года.
Для годового среза проведите отдельный ручной сбор с `--asof 2026-12-31`.
Это дата наблюдения (UTC), не дата окончания Train. Каталог ограничен этой датой,
а для модельных выборок сохраняется прежний запас зрелости 12 месяцев:
релизы по 2025-12-31 включительно. Цель по-прежнему определяется первыми 90 днями
после релиза. Notebook 02 делит допустимые записи на 80/10/10 в хронологическом
порядке отдельно для каждой задачи. Точные даты доступны в `metrics.json`, поля
`splits.periods`; календарные границы в manifest используются для бэктестов.

Перед началом убедитесь, что оба DAG не выполняются, нет ожидающих повторных
попыток и не работает другой CLI/ноутбук. При необходимости приостановите
плановый DAG; pause сам по себе не останавливает выполняющуюся задачу.
После обновления Git проверяйте рабочие папки:

```bash
cd /opt/Steam-ML
docker compose exec -T airflow airflow dags list-runs -d steam_incremental_update
docker compose exec -T airflow airflow dags list-runs -d steam_launch_radar
ls -la data/steam_update/
docker compose exec -T notebook python -m scripts.sync_steam_reviews status --asof 2026-12-16
```

Если остался неподготовленный/неопубликованный срез 16 декабря без стадии
`stage` или журнала публикации, его можно архивировать, не обучая модели дважды.
Архив остаётся в `data/steam_update/_archive/`, успешные полные 90-дневные
окна сохраняются в постоянном кеше. Частичные и неизвестные результаты
повторно запрашиваются на новой дате. Не архивируйте активный сбор.
Уже опубликованный кандидат требует проверенной стандартной очистки;
staged/recovery workspace нужно разрешить через процедуру публикации.

```bash
# Только если старый workspace существует и ещё не staged/published:
docker compose exec -T notebook python -m scripts.sync_steam_reviews archive --asof 2026-12-16 --confirm 'ARCHIVE STEAM RESEARCH'
# Ручной сбор; force обходит порог давности в 45 дней, не блокировки.
# Если прежняя политика full_rescan=true, добавьте --full-rescan.
docker compose exec -T notebook python -u -m scripts.run_steam_refresh --asof 2026-12-31 --force --interval 1.2
docker compose exec -T notebook python -m scripts.sync_steam_reviews status --asof 2026-12-31
```

Продолжайте только при `remaining_apps=0` и `probe_ok=true`. Если загрузка
оборвалась, повторите тот же сбор с тем же asof; существующая очередь сохраняется.
Не запускайте исторические ноутбуки 00/01 для Steam-инкремента.
Далее выполняйте тяжёлые стадии в сервисе notebook, не в Airflow/engine:

```bash
ASOF=2026-12-31
docker compose exec -T notebook python -u -m scripts.sync_steam_reviews features --asof "$ASOF"
docker compose exec -T notebook python -u -m scripts.sync_steam_reviews train --asof "$ASOF"
docker compose exec -T notebook python -u -m scripts.sync_steam_reviews stage --asof "$ASOF"
docker compose exec -T notebook python -m scripts.sync_steam_reviews status --asof "$ASOF"
```

Проверьте `data/steam_update/$ASOF/reports/metrics.json`, `steam_update.json`,
даты фактически найденных релизов `catalog_release_dates` и меток
`labeled_release_dates`, покрытие и SHAP. Не обещайте полный каталог или все отзывы:
срез ограничен доступным ревизионным снимком метаданных и наблюдаемыми окнами Steam.
Только после проверки в период обслуживания переключите модель и витрины.
Сразу после публикации пересчитайте расширенную аналитику, иначе /ready
и /api/v1/metrics могут сообщать о несовместимом снимке.

```bash
docker compose exec -T notebook python -u -m scripts.sync_steam_reviews promote --asof "$ASOF" --confirm 'PUBLISH STEAM UPDATE'
docker compose exec -T notebook python -u -m scripts.analytics --build-only
docker compose exec -T api curl -fsS http://127.0.0.1:8000/ready
docker compose exec -T api curl -fsS http://127.0.0.1:8000/health
```

Не очищайте исследовательскую папку до успешного пересчёта аналитики и проверки
API. Удаление кандидата и rollback-данных отдельно подтверждается командой
`cleanup --asof "$ASOF" --confirm 'DELETE STEAM RESEARCH'`. Архив предыдущего
среза не удаляется автоматически. Возобновите регулярный DAG, если он был включён.

## Восстановление аналитики

| Симптом | Действие |
|---|---|
| `/ready` возвращает 503 | Проверьте наличие снимка и доступ к файлам в API. |
| Снимок устарел, HTTP 409 | Сверьте версию весов, отчёт и данные того же расчёта. |
| Сохранены только веса | Восстановите Parquet того же запуска из резервной копии или подготовьте новый согласованный набор данных. |
| Не видна стоимость ошибок | Передайте обе цены `RADAR_COST_FP` и `RADAR_COST_FN`. Нужны конечные неотрицательные значения с положительной суммой. |

Для отдельного пересчёта аналитики по согласованным данным и весам используйте `docker compose exec -T engine python -m scripts.analytics --build-only`. Команда создаёт новый снимок с бэктестом. Для обычного обновления настроек этот шаг лишний.

## Проверки в изолированной среде

Установите зависимости проекта, включая PySpark и Java, затем запустите проверки из корня проекта. Для варианта без ZeroMQ установите `papermill` и задайте `RADAR_NOTEBOOK_ENGINE=papermill`. Тесты DAG требуют Airflow 2.10.5 и могут выполняться отдельно в контейнере airflow.

```bash
python -m pip install pytest nbconvert
python -m scripts.selfcheck
python -m pytest -q tests
```

Для независимого сравнения графиков и повторного запуска используйте одну временную папку. Этот блок выполняет пять ноутбуков на синтетических данных до запроса подтверждения очистки. В конце Spark проверяет 15 исторических признаков на отдельной копии данных.

```bash
(
  set -e
  export PYTHONPATH="$PWD" RADAR_ANALYTICS_MODE=synthetic
  export RADAR_CHECK_DIR="$(mktemp -d)"
  echo "$RADAR_CHECK_DIR"
  python tests/test_notebooks.py
  python tests/compare_charts.py
  python tests/reproduce.py
  RADAR_CHECK_DIR="$RADAR_CHECK_DIR/parity" SPARK_MASTER='local[2]' python tests/spark_parity.py
)
```

Для проверки интерфейса нужны Playwright, Chromium и собранный `frontend/dist`. В том же окружении после `test_notebooks.py` выполните `(cd frontend && npm ci && npm run build)`, затем `python tests/check_browser.py`. При необходимости укажите путь к Chromium в `RADAR_CHROMIUM`.

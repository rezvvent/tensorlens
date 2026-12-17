# TensorLens · Run Observatory

**0.1.0 / Phase 1.** Локальная панель наблюдения за eager-обучением PyTorch. Записывает метрики, статистику градиентов, системные показания и объяснимые предупреждения. Не вмешивается в forward, backward и работу оптимизатора.

## Быстрый запуск

Python 3.11+ и PyTorch 2.x; CPU достаточно. Для пересборки панели нужен Node.js 20.19+/22+. Исходники панели находятся в `frontend/`; собери её перед первым запуском.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install '.[server,torch]'
npm ci --prefix frontend
npm run build --prefix frontend
# Для отдельной CPU-сборки см. примечание ниже.
tensorlens serve
```

Открой `http://127.0.0.1:8765/`. Во втором терминале в корне проекта (активируй то же окружение):

```bash
python examples/train_cpu.py --inject-nan-at 30
```

Это настоящее SGD-обучение классификатора на синтетической выборке, не заранее записанная телеметрия. На 30-м шаге пример вызывает NaN в loss и градиентах и намеренно пропускает испорченное обновление, чтобы последующие шаги продолжили обучение. Посмотри **Diagnostics**: добавятся `nonfinite loss` и `nonfinite gradient`. Убери флаг, чтобы запустить без этой демонстрации. **Pause view** замораживает только картинку, данные продолжают поступать.

Для выбора CPU-сборки Linux/Windows можно сначала установить PyTorch из CPU-индекса поставщика: `python -m pip install 'torch>=2.2,<3' --index-url https://download.pytorch.org/whl/cpu`, затем `python -m pip install '.[server]'`. Выбери сборку PyTorch, подходящую своей ОС и GPU; для чтения NVML дополнительно установи `.[nvidia]`. Отсутствующие показания обозначаются N/A.

Пересборка клиента: `npm ci --prefix frontend && npm run build --prefix frontend`. Сборка также может быть передана серверу через `tensorlens serve --web-dir frontend/dist`. Без исходного checkout или собранного клиента установка только wheel запускает API и SDK, но не веб-панель. Готовые wheel и sdist не опубликованы; название дистрибутива нужно проверить перед официальным релизом.

## SDK

```python
from tensorlens import Monitor, MonitorConfig

cfg = MonitorConfig(capture_every=10, include=("encoder.*", "*head*"))
with Monitor(model, optimizer, project="ml", run_name="baseline", config=cfg,
             tags=["cpu"], hparams={"batch_size": 64}) as monitor:
    for step, (x, y) in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        monitor.capture_gradients(step=step)
        optimizer.step()
        monitor.log(step=step, loss=loss.detach(), batch_size=len(x), epoch=0,
                    learning_rate=optimizer.param_groups[0]["lr"], score=0.5)
```

- `start()`/контекст запускают один run. `pause()` и `resume()` отключают/возобновляют сбор training-метрик, не останавливая модель; heartbeat и hardware продолжаются. `stop()`/`close()` завершают и ограниченно дожидаются выгрузки. `flush(timeout)` возвращает `False`, если очередь не успела опустеть или в текущем run уже были потери; это не подтверждение сохранности в аварийном завершении процесса. `dropped_events` и `transport.buffer.dropped_by_type` помогают увидеть потери локально.
- Смешанная точность: после `scaler.scale(loss).backward()` вызови `scaler.unscale_(optimizer)`, затем `capture_gradients` и только потом clipping/step для статистики **до** clipping. Для статистики **после** clipping поменяй местами capture и clipping. При gradient accumulation захватывай один раз на фактическом шаге оптимизатора, а не на каждом микробатче.
- `log` принимает `split="validation"`, `accuracy`, `learning_rate`, `batch_size`, `epoch`, `step_time_ms`, `samples`/`tokens`, `total_steps` и дополнительные числовые метрики. Из размера и времени получаются throughput и ETA. Без точного `step_time_ms` training time оценивается по интервалам между соседними вызовами. Для нескольких optimizer parameter groups по умолчанию используется LR первой группы; передавай остальные явными метриками.
- Градиенты именуются по параметрам (`layer.weight`, `layer.bias`). Общий параметр учитывается один раз. Frozen, missing, empty и unsupported (например, sparse/MPS) не считаются ошибками. Нормы и min/max считаются по конечным значениям, а NaN/Inf учитываются отдельно; std популяционное. У гистограммы фиксированные симметричные логарифмические пороги и детерминированная подвыборка, поэтому она не меняет RNG. `histogram_samples=0` отключает гистограмму.
- Настройки экономии: `scalar_every`, `capture_every`, `include`/`exclude` (glob), `max_layers`, `histogram_samples`, `hardware_interval`, `queue_capacity` и `batch_size`. Захват всё равно занимает CPU/GPU время. На CUDA сводные векторы переводятся на хост по устройствам; scalar tensor `.item()` и CUDA-сводки могут синхронизировать устройство. SDK не хранит графы/тензоры в очереди; временные массивы редукции освобождаются в пределах сбора.
- Правила: NaN/Inf без warmup; затем предупреждения об исчезающих/взрывающихся градиентах, устойчивом замедлении и заполнении VRAM. У диагнозов есть код, шаг, контекст, порог, наблюдаемое значение, объяснение, тяжесть, уверенность и следующее действие. Это эвристики, не автоматическая «починка». Пороги задаются через `DiagnosticConfig`.

## API, CLI и безопасность

- `tensorlens doctor`, `status`, `projects`, `runs --project ml` поддерживают `--endpoint` / `TENSORLENS_ENDPOINT`. `tensorlens serve --db local.sqlite --port 8765`. Проекты объединяют запуски по имени; описание, теги и гиперпараметры относятся к запуску.
- REST и WebSocket: [контракт](contract.md), также `/docs` и машинная JSON Schema `/api/v1/schema/events`. Хранилище SQLite WAL, миграции Alembic. Глубокие очереди в БД для SDK и автоматического retention нет: контролируй размер БД и резервируй её штатным SQLite backup, не копируй один файл активной WAL-базы вслепую.
- Сервер слушает loopback по умолчанию, Host allowlist и CORS ограничены. Для удалённого доступа выставляй `TENSORLENS_TOKEN`, `TENSORLENS_ALLOWED_HOSTS` (имена через запятую) и при необходимости `TENSORLENS_ORIGINS` (точные URL через запятую). Используй TLS у локального reverse proxy для внешних соединений и закрой прямой порт. SDK отклоняет незашифрованные endpoint за пределами loopback. Удалённый токен не уходит в URL или историю WebSocket.
- `docker compose up --build` использует loopback-порт хоста, persistent volume и требует `TENSORLENS_TOKEN`; код сборки приложен, Docker не запускался в проверочной среде. Не присылай секреты в названиях, тегах или метриках: метаданные очищаются по типовым названиям и шаблонам, но это не полноценный DLP. Не раскрывай API в публичную сеть: один оператор, без разграничения пользователей, без pickle, внешней аналитики или LLM.

## Проверка и roadmap

```bash
python -m pip install '.[server,test]'
python -m pytest -q
ruff check packages/sdk/tensorlens server/app tests examples benchmarks scripts
npm run build --prefix frontend
python scripts/verify_live.py --benchmark
```

[Результаты реальных прогонов, цифры и ограничения](verification.md) · [Архитектура](architecture.md) · [Roadmap](roadmap.md) · [Apache 2.0](../LICENSE).

![Панель TensorLens с данными реального CPU-прогона](dashboard.jpg)

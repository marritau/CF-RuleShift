# CF-RuleShift

Единый актуальный экспериментальный протокол для baseline и transfer-веток:
[`docs/METHOD_SPEC.md`](docs/METHOD_SPEC.md).

Репозиторий исследовательского проекта о переносе информации из табличных
фундаментальных моделей в компактную модель на логических правилах. На текущем
этапе реализован **label-only baseline**: он обучается только по истинным меткам
класса и не использует прогнозы модели-учителя. В следующих этапах с ним будут
сравниваться probability, ranking и structural transfer при одинаковом бюджете
интерпретируемости.

## Что делает baseline

Baseline реализован для трёх бинарных задач: покупка в интернет-магазине, отмена
бронирования и мошенническая транзакция. Общий путь построения модели следующий:

1. Специализированный загрузчик приводит целевую переменную к 0/1, объединяет
   таблицы при необходимости и исключает заранее определённые leakage-поля.
2. Данные делятся на train/validation/calibration/test в пропорции 60/20/10/10.
   Online Shoppers использует stratified split, Hotel Booking и IEEE-CIS —
   chronological split без разделения одинаковых временных меток.
3. Преобразование признаков обучается только на train: числовые пропуски
   заполняются медианой, категориальные признаки кодируются one-hot encoding.
4. ExtraTrees и XGBoost обучаются только на train и используются как генераторы
   кандидатных логических правил. Пути деревьев преобразуются в условия вида
   `PageValues > 5 AND VisitorType_Returning >= 0.5`.
5. Удаляются противоречивые, слишком редкие, слишком частые и функционально
   одинаковые правила. Длина правила в основной конфигурации ограничена тремя
   условиями.
6. Из правил формируется бинарная матрица: 1 означает, что правило сработало для
   объекта, 0 — что не сработало.
7. На полной бинарной матрице обучается логистическая модель с фиксированной
   регуляризацией: group-lasso с весом правила `sqrt(длины)` и ridge. В основной
   конфигурации используются `lambda=0.0025` и `rho=1e-4`; сетка `C` и выбор
   регуляризации по validation не применяются.
8. После обучения правила ранжируются по норме коэффициента, и только на этом
   этапе остаются не более 64 правил. Модель после обрезания повторно не
   обучается.
9. На calibration отдельно обучаются identity, Platt и isotonic calibration.
   Все три варианта публикуются параллельно; победитель автоматически не
   выбирается.
10. Test не участвует в генерации правил, preprocessing, фильтрации, обучении,
   отборе правил или калибровке и используется только для итоговой оценки.

Ограничения в 64 активных правила и три условия на правило являются
предварительными настройками эксперимента, а не неизменными свойствами метода.
Их устойчивость позднее должна проверяться sensitivity analysis.

## Данные и dataset-specific протоколы

Файл датасета находится в `data/raw/online_shoppers.csv`. Исходный набор содержит
12 330 сессий и 17 признаков; после удаления 125 точных дубликатов в эксперименте
используются 12 205 строк. Доля покупок составляет около 15,6%.

Источник: Sakar and Kastro (2018), *Online Shoppers Purchasing Intention Dataset*,
UCI Machine Learning Repository, <https://doi.org/10.24432/C5F88Q>, лицензия
CC BY 4.0.

Датасет небольшой (около 1 МБ) и хранится в репозитории. Перед split удаляются
125 точных дубликатов; это решение должно сопровождаться sensitivity analysis,
поскольку идентификатора сессии в данных нет.

Hotel Booking Demand содержит 119 390 бронирований. Прогноз определяется в момент
создания бронирования, поэтому исключаются `reservation_status`,
`reservation_status_date`, `assigned_room_type`, `booking_changes` и
`days_in_waiting_list`. Строки не дедуплицируются: без booking ID одинаковые строки
могут соответствовать разным бронированиям. Разбиение выполняется по дате прибытия.

IEEE-CIS содержит 590 540 транзакций и 433 признака после объединения transaction
и identity по `TransactionID`. `TransactionID` исключается, а split выполняется по
`TransactionDT`. Рабочая конфигурация равномерно выбирает 30 000 наблюдений по
всему временному диапазону до split. Это предварительный вычислительный протокол,
общий для будущих baseline и teacher-вариантов, а не свойство метода. Категории
ограничиваются двадцатью one-hot уровнями с объединением редких уровней.

## Структура проекта

```text
configs/
  online_shoppers_baseline.yaml   baseline Online Shoppers
  hotel_booking_baseline.yaml     temporal baseline Hotel Booking
  ieee_cis_baseline.yaml          temporal baseline IEEE-CIS на общей подвыборке
data/raw/
  online_shoppers.csv             исходный датасет
  hotel_bookings.csv              локально, исключён из Git
  ieee_cis/                       локально, исключён из Git
src/cf_ruleshift/
  config.py                       чтение и проверка конфигурации
  data/                           загрузка, разбиение и preprocessing
  rules/                          представление, извлечение и фильтрация правил
  models/baseline.py              group-lasso + ridge и post-training top-64
  models/calibration.py           identity, Platt и isotonic calibration
  evaluation/metrics.py           метрики качества
  pipelines/common.py             общие splits, preprocessing и baseline rule matrices
  pipelines/train_baseline.py     обучение и оценка только label-only student
docs/METHOD_SPEC.md                решения, инварианты и открытые вопросы метода
tests/                             автоматические проверки
outputs/                           локальные результаты запусков; Git их игнорирует
```

## Установка

Из корня проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev,xgboost]"
```

Каталог `.venv` локальный и не добавляется в Git.

## Автоматические проверки

```powershell
.\.venv\Scripts\python -m pytest -q
```

Проверки охватывают раздельность частей данных, обработку новых категорий,
удаление дубликатов, корректность логических условий, фильтрацию одинаковых
правил, извлечение путей XGBoost, штраф `sqrt(длины)`, применение top-k после
обучения, выбор калибровки, соблюдение бюджета и точное восстановление сырого
score из свободного коэффициента и вкладов активных правил.

## Аналитика датасетов

Модуль `cf_ruleshift.data.dataset_audit` проверяет свойства данных, которые
непосредственно влияют на экспериментальный протокол: баланс классов, пропуски,
дубликаты, cardinality категорий, идентификаторы, временные признаки и известные
post-outcome поля. Вместо универсальной рекомендации он формирует отдельное
решение о split, метриках, preprocessing risks и применимости teacher model для
каждого датасета.

Online Shoppers уже находится в репозитории:

```powershell
.\.venv\Scripts\python -m cf_ruleshift.pipelines.audit_datasets online_shoppers
```

Hotel Booking Demand можно скачать и проверить одной командой:

```powershell
.\.venv\Scripts\python -m cf_ruleshift.pipelines.audit_datasets hotel_booking --download
```

Для IEEE-CIS сначала необходимо принять правила соревнования Kaggle и настроить
Kaggle API. Пакет командной строки устанавливается дополнительной зависимостью:

```powershell
.\.venv\Scripts\python -m pip install -e ".[analysis]"
.\.venv\Scripts\python -m cf_ruleshift.pipelines.audit_datasets ieee_cis --download
```

IEEE-CIS занимает значительно больше памяти и дискового пространства, чем два
других набора. Для быстрой технической проверки загрузчика можно добавить,
например, `--max-rows 100000`, но отчёт по ограниченному числу строк считается
предварительным. Решения для финального эксперимента должны основываться на
полном наборе данных.

Отчёты записываются в `outputs/dataset_audit/` одновременно в JSON для кода и в
Markdown для чтения. Скачанные Hotel Booking и IEEE-CIS исключены из Git; уже
отслеживаемый небольшой Online Shoppers остаётся в репозитории.

## Запуск baseline

```powershell
.\.venv\Scripts\python -m cf_ruleshift.pipelines.train_baseline `
  --config configs/online_shoppers_baseline.yaml

.\.venv\Scripts\python -m cf_ruleshift.pipelines.train_baseline `
  --config configs/hotel_booking_baseline.yaml

.\.venv\Scripts\python -m cf_ruleshift.pipelines.train_baseline `
  --config configs/ieee_cis_baseline.yaml
```

В последнем проверочном запуске Online Shoppers занял около 10 секунд, Hotel
Booking — 124 секунды, IEEE-CIS — 228 секунд. Время зависит от процессора,
памяти и версий библиотек.

## Результаты и файлы запуска

Каждая конфигурация записывает результаты в `outputs/<dataset>/baseline/`:

- `data_summary.json` — размер, типы признаков, пропуски и доля класса;
- `split_indices.json` — индексы зафиксированных частей данных;
- `metrics_validation_by_calibration.json` и
  `metrics_test_by_calibration.json` — AUROC, Average Precision (AP), log loss
  и Brier score отдельно для identity, Platt и isotonic;
- `metrics_validation_full_uncalibrated.json` и
  `metrics_test_full_uncalibrated.json` — качество полной penalised-модели до
  сокращения до top-64;
- `metrics_validation_uncalibrated.json` — те же показатели до калибровки;
- `metrics_test_uncalibrated.json` — test-показатели исходной вероятности для
  отделения изменения discrimination от эффекта калибровки;
- `selection_diagnostics.json` — сравнение полного penalised score и top-64 на
  `D_select` с диагностическим порогом эквивалентности AUROC 0,002;
- `complexity.json` — количество правил по источникам на каждом этапе,
  результаты фильтрации, число ненулевых правил до top-64, параметры
  регуляризации и список опубликованных вариантов калибровки;
- `active_rules.csv` — текст активных правил, источник, support и коэффициент;
- `predictions_test.csv` — истинные метки и вероятности на test;
- `model.joblib` — preprocessing, преобразователь правил и обученная модель;
- `timing.json` — время генерации правил, обучения и inference.

Результаты новой реализации с seed 42:

| Датасет | Кандидатов | ExtraTrees / XGBoost в сыром пуле | Активных правил | Калибровка | Test AUROC | Test AP | Log loss | Brier |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Online Shoppers | 1261 | 978 / 649 | 64 | Platt | 0,938 | 0,789 | 0,216 | 0,065 |
| Hotel Booking | 1065 | 974 / 661 | 64 | isotonic | 0,825 | 0,702 | 0,469 | 0,160 |
| IEEE-CIS, 30k | 1273 | 940 / 688 | 55 | Platt | 0,831 | 0,317 | 0,127 | 0,032 |

Все три оптимизатора сошлись. На `D_select` top-64 оказался эквивалентен полной
penalised-модели в пределах AUROC 0,002 для Online Shoppers и IEEE-CIS. Для
Hotel Booking снижение составило 0,00238, немного превысив диагностический
порог. Фиксированный бюджет при этом не ослабляется; этот результат учитывается
при интерпретации ограниченной ёмкости student model.

Диапазон 1016–1275 кандидатов достигнут настройкой числа деревьев отдельно для
каждого датасета, а не искусственным обрезанием готового списка. Pipeline
отдельно записывает сырые, синтаксически уникальные, отфильтрованные и финальные
количества правил по ExtraTrees и XGBoost. ExtraTrees преобладает в сыром пуле,
но это не требует его преобладания среди выбранных коэффициентами правил.

## Воспроизводимость и ограничения

- Все случайные компоненты получают seed из конфигурации.
- Все варианты CF-RuleShift должны использовать те же разбиения, preprocessing,
  student architecture, метрики и бюджет сложности, что и baseline.
- Результаты в `outputs/` воспроизводимы и поэтому не хранятся в Git.
- Текущие числа являются одиночными техническими запусками, а не финальными
  оценками: нужны повторные seeds, доверительные интервалы и sensitivity analysis.
- Размер подвыборки IEEE-CIS, лимит категорий и бюджет 64/3 являются рабочими
  настройками и должны быть отдельно обоснованы экспериментально.
- Tabular foundation model и её прогнозы в данный baseline не входят; их перенос
  будет добавляться отдельными экспериментальными вариантами.

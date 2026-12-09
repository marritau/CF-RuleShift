# CF-RuleShift: единый экспериментальный протокол

Версия: `2026-12-01-v2`

Обновлён: 2026-12-01

Статус: **рабочая спецификация предварительных экспериментов**

Это единственный источник истины для кода, конфигураций, README, proposal,
таблиц и презентации. Старые материалы, противоречащие этому файлу, должны быть
исправлены, а не использоваться как альтернативный протокол.

## 0. Исследовательский вопрос

В каких условиях информация табличного учителя улучшает качество компактного
ансамбля коротких правил при сопоставимом доступе к разметке и одинаковых
ограничениях сложности?

Основное сравнение: Label-only, Probability, Ranking и Structural. Ranking
включает контроль без учителя, Structural — контроль ёмкости словаря.
Отрицательный результат сохраняется и означает отсутствие подтверждённой
пользы в изученных условиях, а не принципиальную невозможность переноса.

Дополнение 2026-12-09: внешние сравнения готовятся в ветке `experiments`.
Состав, проверенные источники и препятствия воспроизведения зафиксированы в
[`EXTERNAL_BENCHMARK_PLAN.md`](EXTERNAL_BENCHMARK_PLAN.md). Этап 1 — аудит
источников — завершён. На этапе 2 реализованы общий протокол, адаптеры обычных
классификаторов, контракт калибровки и проверка реальных данных/артефактов:
[`EXTERNAL_BENCHMARK_PROTOCOL.md`](EXTERNAL_BENCHMARK_PROTOCOL.md).
Дополнительное сокращение данных запрещено (требование 2026-12-09): сохранены
исходные для текущего сравнения 12 205 / 119 390 / 30 000 строк и те же четыре
разбиения. На этапе 2 предикторы на реальных данных не обучались. Runtime-интеграция
внешних статей остаётся задачей их этапов и имеет явно перечисленные ограничения.
Текущий протокол внутренних сравнений этим дополнением не меняется.

Этап 3 завершён 2026-12-09 в `experiments`: чистый TabPFN V3.5 Fast из
проверенного кэша, LR, ExtraTrees, XGBoost, дерево глубины 3 и RuleFit посчитаны
на трёх датасетах. Таблицы и ограничения:
[`EXTERNAL_BENCHMARK_RESULTS.md`](EXTERNAL_BENCHMARK_RESULTS.md).
Для внешнего RuleFit используется native fixed-alpha режим без ограничения
числа правил (API игнорирует max_rules при заданном alpha); actual complexity
публикуется отдельно. Исходная вероятность imodels не заменяется sigmoid.
Новые inference timings относятся к полному CPU predictor с preprocessing и
тремя калибровками, batch 1000, warmup 1, repeats 5. Старые одиночные timings
CF-RuleShift непосредственно с ними не сравниваются. Внешние методы остальных
статей не объявляются реализованными.

Этап 4 (2026-12-10) выполняется. Native BA-Trees: полные запуски на Online
Shoppers и Hotel; IEEE-CIS — timeout 300 секунд без метрик ученика. TabProbe:
реализованы полный поток запросов, train-fitted discretisation, native CBA M2
и самостоятельный predictor. Согласовано V3.5 Fast, estimators 1/1/2 и контексты
1000/5000/5000 (EX-TP-01, EX-TP-02). На Online Shoppers получены и независимо проверены
метрики всех трёх калибровок. Hotel — пилот одного признака по всем запросам;
IEEE-CIS пока не запущен. Числа и ограничения:
[`EXTERNAL_EXTRACTION_RESULTS.md`](EXTERNAL_EXTRACTION_RESULTS.md).

Дополнение 2026-12-10: по запросу подготовлены переносимые входы и Kaggle-ноутбук
для оставшихся доступных сравнений; состав и различия native-методов описаны в
[`KAGGLE_EXPERIMENTS.md`](KAGGLE_EXPERIMENTS.md). TabICL/TabDPT оцениваются как
самостоятельные FM; повторение всех внутренних transfer-методов с ними в этот
запуск не добавлено. GPU-исполнение пока не проверено. Входные файлы сверяются
с `configs/benchmarks/kaggle_input_lock.json`, без повторного сокращения данных.

## 1. Зафиксированные решения

| ID | Решение | Источник |
|---|---|---|
| D-001 | Label-only baseline не получает probabilities, пары, веса или правила учителя. | User correction 2026-11-28 |
| D-002 | Модель обучается на полной бинарной матрице всего отфильтрованного словаря. | User correction 2026-11-28 |
| D-003 | Objective использует mean BCE, length-weighted L1 `lambda * sum(sqrt(length) * abs(beta))` и ridge `rho/2 * ||beta||²`; `lambda=0.0025`, `rho=1e-4`. При одном коэффициенте на правило это взвешенный L1. | User decision 2026-11-29; код verified в main `8a9a79c` |
| D-004 | После оптимизации сохраняются не более 64 ненулевых правил с максимальным `abs(beta)`. Нулевые правила не добавляются; refit после top-64 отсутствует. | User corrections 2026-11-28 |
| D-005 | Максимум три условия в правиле. 64/3 — рабочая точка, а не доказанный оптимум или гарантия понятности. | Supervisor/user corrections 2026-11-28/29 |
| D-006 | Identity, Platt и isotonic fit выполняются на calibration и публикуются параллельно без выбора победителя. Identity — исходная `sigmoid(score)`; raw и identity не два разных метода. | User decision and supervisor comments 2026-11-29 |
| D-007 | Test используется только для окончательной оценки и не участвует в preprocessing, генерации правил, обучении, top-64 или калибровке. | Agreed protocol 2026-11-28/29 |
| D-008 | `D_select` — validation. Диагностически считается `AUROC_full - AUROC_top64` по некалиброванным score. Порог 0.002 ничего не настраивает и не исключает. | User decision and supervisor comments 2026-11-29 |
| D-009 | Probability: `alpha=0.5`, `tau=1`; параметры не выбираются по validation. | User correction 2026-11-28 |
| D-010 | Ranking: labels задают направление; 16 teacher-hard + 16 случайных negatives; веса 1/0.25; `beta=0.2`; параметры фиксированы. | User/supervisor correction 2026-11-28/29 |
| D-011 | Ranking без учителя — обязательный контроль: то же направление, `beta=0.2`, 32 случайных negatives и единичные веса. | Supervisor comments 2026-11-29 |
| D-012 | Structural expanded-pool добавляет teacher-derived правила, но student coefficients обучаются только по labels. | User-approved direction 2026-11-29 |
| D-013 | Structural обязан иметь контроль, сопоставимый с baseline по числу кандидатов и распределению длин. | Supervisor comments 2026-11-29 |
| D-014 | Учитель не требуется при inference готового student. | Agreed method contract 2026-11-28/29 |
| D-015 | Для одного датасета teacher configuration должна совпадать между transfer-методами. | User decision 2026-11-29 |
| D-016 | Итоговое сравнение дополнительно публикует число ненулевых правил до top-64, суммарное число условий, число используемых признаков, среднее число сработавших правил на test-объект, размер deployment bundle и нормированное время inference. | User request 2026-12-01 |

## 2. Данные и внешние разбиения

Общие доли: train 60%, validation 20%, calibration 10%, test 10%.

| Датасет | Объём | Разбиение | Дубликаты |
|---|---:|---|---|
| Online Shoppers | полный после удаления точных дублей | стратифицированное, seed 42 | точные дубли удаляются до split |
| Hotel Booking | полный подготовленный набор | хронологическое по `__split_time`; одинаковые timestamps не разделяются | строки сохраняются; dedup sensitivity отложен |
| IEEE-CIS | temporal-uniform 30 000 | хронологическое по `TransactionDT`; одинаковые timestamps не разделяются | аудит не обнаружил точных дублей |

Индексы сохраняются в `split_indices.json` и обязаны совпадать у всех методов
одного датасета.

### Leakage-контроль

- Preprocessing fit выполняется только на train.
- Остальные части только transform уже обученным preprocessing.
- Hotel исключает `reservation_status`, `reservation_status_date`,
  `assigned_room_type`, `booking_changes`, `days_in_waiting_list`.
- IEEE-CIS исключает `TransactionID`; `TransactionDT` используется для split.
- Собственная query-строка и её label исключаются из teacher context.
- Эквивалентные строки-дубликаты пока не группируются между фолдами; это O-001.

## 3. Общие инварианты preprocessing и student

Все семейства используют одинаковые splits, train-fitted preprocessing,
student architecture, регуляризацию, top-64 и оценочный протокол. Probability
и Ranking используют тот же label-derived словарь и rule matrices, что baseline.
Structural может менять только кандидатный словарь.

Правила извлекаются из путей ExtraTrees и XGBoost. Удаляются синтаксические
дубли, противоречия, неподдержанные правила и совпадающие train activations.
Совпадение activations на train не доказывает глобальную эквивалентность.
Диапазон 1016–1275 — диагностический ориентир baseline, не hard cap.

Score и исходная вероятность:

`z(x) = beta_0 + sum_j beta_j r_j(x)`

`p_raw(y=1|x) = sigmoid(z(x))`.

После калибровки `p_cal(y=1|x) = g(z(x))`, где `g` — identity, Platt или
isotonic.

## 4. Полная модель и top-64

Сначала оптимизируются коэффициенты всех кандидатов. Ненулевые правила затем
ранжируются по `abs(beta)`; сохраняются первые `min(64, n_nonzero)`. Intercept
и выбранные коэффициенты не переобучаются.

Для validation сохраняются метрики полной модели и top-64. Основной deployable
predictor — top-64. `D_select` используется только для отчёта о потере качества.

## 5. Teacher protocol

### Идентификация

Предварительный учитель использует библиотеку `tabpfn`, enum
`ModelVersion.V3_5_FAST` и local inference. Каждый запуск сохраняет:

- версию `tabpfn` и фактический checkpoint;
- model enum, `n_estimators`, CPU/GPU device;
- `ignore_pretraining_limits` и prediction batch size;
- requested/actual context size и teacher inference time.

Одного названия «TabPFN 3.5 Fast» недостаточно.

### Cross-fitting

Train делится на три стратифицированных фолда. Для каждого фолда query-строки
предсказываются по context остальных фолдов; собственная строка и label
исключены. После трёх проходов каждая train-строка имеет одну OOF teacher
probability. Validation, calibration и test предсказываются с context из train;
их labels учителю не передаются.

Рабочие caps: Online 1000, Hotel 5000, IEEE-CIS 5000. Это вычислительная точка,
не доказанный оптимум. Внутри датасета cap совпадает для трёх transfer-методов.

### Проверенные факты окружения на 2026-11-30

| Параметр | Значение | Источник |
|---|---|---|
| Python | 3.12.4 | локальное окружение `.venv`, проверено 2026-11-30 |
| `tabpfn` | 10.3.0 | `importlib.metadata`, проверено 2026-11-30 |
| Model enum | `ModelVersion.V3_5_FAST` | teacher adapter/config contract |
| Загруженный checkpoint | `tabpfn-v3.5-fast-20260909.safetensors` | наблюдавшийся вывод загрузки 2026-11-29 |
| Device | CPU | три набора transfer configs |
| `n_estimators` | Online 1; Hotel 1; IEEE-CIS 2 | transfer configs; одинаково между методами внутри датасета |
| Prediction batch size | 4096 | transfer configs |

## 6. Четыре семейства

### Label-only

`L = L_sup + lambda sum_j sqrt(length_j)|beta_j| + rho/2 ||beta||²`.

### Probability

`L = L_sup(y,p_s) + alpha L_prob(p_T,p_s) + regularisation`, где
`alpha=0.5`, `tau=1`. Эффективная target при двух BCE:
`t=(y+alpha*p_T)/(1+alpha)`, то есть доля labels 2/3, teacher 1/3.

### Ranking

Teacher-guided: labels задают `positive > negative`; 16 hard negatives имеют
наибольшую teacher probability, 16 выбираются случайно из оставшихся; вес 1
при согласии teacher ordering с labels и 0.25 иначе; objective содержит
`0.2 L_rank`.

Обязательный no-teacher control: 32 случайных negatives, все веса 1, остальные
компоненты совпадают. Label-only vs control показывает эффект pairwise loss;
control vs teacher-guided — дополнительный эффект учителя.

### Structural

Expanded-pool: auxiliary tree regressors fit на OOF teacher probabilities; их
пути становятся teacher-derived rules; общий пул фильтруется; student coefficients
fit только по labels.

Capacity control имеет baseline candidate count и baseline length histogram.
Текущий implementation default: teacher-derived rules имеют приоритет внутри
квоты каждой длины, остаток заполняется label-derived rules. Эта политика ещё
не утверждена как финальное свойство метода (O-002).

## 7. Калибровка

Calibration не выбирает student, словарь, regularisation, alpha, beta, pair
policy или budget. На одном score независимо fit выполняются identity, Platt и
isotonic. Все три публикуются; winner отсутствует. Temporal calibration —
отдельный будущий эксперимент.

## 8. Метрики и артефакты

Качество: AUROC, Average Precision, log loss/NLL, Brier score. Teacher получает
те же четыре метрики. Для raw student probability диагностически считаются
MAE, RMSE и agreement с teacher при пороге 0.5; ни одна из этих мер пока не
объявляется основной метрикой близости (O-003).

Сложность и стоимость:

- raw/unique/filtered/nonzero/active rule counts;
- правила по источникам и длинам;
- общее число условий и используемых признаков;
- среднее/максимальное число сработавших правил на объект;
- размер inference bundle;
- rule generation, teacher prediction, student fit и inference time.

Каждый полный запуск сохраняет `protocol_version`, git commit, config, seed,
dataset summary, split indices, teacher metadata, pool diagnostics, full/top-64
metrics, три calibration-варианта, predictions, active rules, timing и model.
Outputs разных протоколов не смешиваются и не перезаписываются частично.

## 9. Статус на 2026-12-01

| Компонент | Статус | Подтверждение |
|---|---|---|
| Label-only | IMPLEMENTED; чистые проверочные запуски трёх датасетов выполнены | `main`; метрики в `README.md`, локальные артефакты в `outputs/` |
| Общая baseline-инфраструктура | IMPLEMENTED | `main` |
| Общая teacher-инфраструктура | IMPLEMENTED в `main`: protocol, TabPFN adapter, leakage-controlled cross-fitting и единый формат артефактов | `main`; полный набор 29 tests |
| Общая evaluation-инфраструктура | IMPLEMENTED в `main`: три параллельные калибровки, диагностическая близость teacher/student, сопоставимые метрики, complexity и timing contract | `main`; полный набор 29 tests |
| Probability | IMPLEMENTED; текущий протокол выполнен на трёх датасетах | `method/probability-transfer`; commit `fe26c91`; 37 tests; метрики в сводной таблице `README.md` |
| Ranking + no-teacher control | IMPLEMENTED; текущий протокол выполнен на трёх датасетах | `method/ranking-transfer`; 38 tests; метрики в сводной таблице `README.md` |
| Structural + capacity control | IMPLEMENTED; текущий протокол выполнен на трёх датасетах | `method/structural-transfer`; 32 tests; метрики в сводной таблице `README.md` |
| Сводные результаты этапа 8 | IMPLEMENTED: identity/Platt/isotonic, качество, сложность, время и краткая интерпретация для шести вариантов на трёх датасетах | `README.md`; `docs/RESULTS.md`; `scripts/augment_complexity_metrics.py` |
| Proposal и презентация | OUTDATED | обновить после основных запусков |

## 10. Открытые вопросы

| ID | Вопрос | Текущий default | Срок |
|---|---|---|---|
| O-001 | Group-aware обработка эквивалентных строк в split/cross-fitting? | Исключается собственная строка; эквивалентные отдельно не группируются. | До финальных teacher-запусков или sensitivity |
| O-002 | Финальная политика matched Structural control? | Teacher-first внутри baseline length quotas. | После первого контрольного запуска и обсуждения |
| O-003 | Основная метрика близости student к teacher? | MAE, RMSE и agreement@0.5 считаются диагностически по raw probabilities; основная мера не выбрана. | До итоговых таблиц |
| O-004 | RESOLVED 2026-12-01: единая реализация used features, activations per object и model size. | Метрики вычисляются по сохранённому deployment bundle и test rule matrix скриптом `scripts/augment_complexity_metrics.py`; определение зафиксировано D-016. | Закрыто на этапе 8 |
| O-005 | Более тяжёлый teacher? | V3.5 Fast только для предварительных экспериментов. | После проверки гипотез |
| O-006 | Внешние ориентиры: strong tabular classifier и compact tree? | Не выбраны. | До итоговой таблицы |
| O-007 | Автоматически сохранять `protocol_version`, git commit и полный config в outputs. | Требование уже зафиксировано, единая реализация ещё не перенесена в main. | До чистых запусков |

## 11. Отложенные эксперименты

- ExtraTrees-only vs XGBoost-only vs объединение;
- разные budgets, lengths, context sizes и label volumes;
- повторные seeds и интервальные оценки;
- более тяжёлый teacher и temporal calibration;
- alternative structural prioritisation;
- Probability+Ranking и полный комбинированный вариант;
- устойчивость правил и вкладов.

No-teacher Ranking и matched Structural не отложены: они обязательны.

## 12. Реестр отклонений

Утверждённых отклонений от `2026-11-30-v1` пока нет.

| ID | Где | Требование | Наше поведение | Статус |
|---|---|---|---|---|
| — | — | — | — | Нет зарегистрированных отклонений |

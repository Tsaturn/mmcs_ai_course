# Второй цикл QLoRA

Эксперимент завершён: [отчёт](REPORT.md). На новом test: исходная модель 18/63,
v1 60/63, v2 63/63. На прежнем test: v1 56/67, v2 58/67, новых регрессий нет.
Девять прежних ошибок сохраняются. 63/63 — результат конкретной автоматической
проверки на шаблонном наборе, а не гарантия для любых запросов.
[Готовый адаптер v2](../../adapters/aligned-v2/) можно запустить без повторного обучения.

Дополнительные инструкции и продолжение обучения адаптера v1. Первая версия сохраняется.
Новый test зафиксирован до прогонов моделей. Он проверяет другие формулировки и
контекст из трёх мест; это синтетический шаблонный holdout, не независимый экспертный набор.

Данные: 704 train (519 replay + 185 новых), 34 dev, 63 test.
Исходный test из 67 сценариев не добавляется в обучение и служит проверкой регрессий.
Его типы ошибок уже известны, поэтому он не считается новой независимой оценкой.
Новые train/dev/test не пересекаются по полным prompts и контекстным ID.

Из корня третьей лабораторной, с остановленным сервером модели:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m lab3.train --steps 80 --lr 0.0001 --name aligned-v2 --init-adapter adapters/aligned --data-dir experiments/v2/data
.\.venv\Scripts\python.exe -X utf8 -m lab3.evaluate_v2 --name base-test
.\.venv\Scripts\python.exe -X utf8 -m lab3.evaluate_v2 --name v1-test --adapter adapters/aligned
.\.venv\Scripts\python.exe -X utf8 -m lab3.evaluate_v2 --name v2-test --adapter adapters/aligned-v2
.\.venv\Scripts\python.exe -X utf8 -m lab3.evaluate_v2 --name v2-dev --split dev --adapter adapters/aligned-v2
.\.venv\Scripts\python.exe -X utf8 -m lab3.evaluate --name v2-regression --adapter adapters/aligned-v2
.\.venv\Scripts\python.exe -X utf8 -m lab3.report_v2
```

Существующие адаптеры и JSONL не перезаписываются. При повторении выбирайте новые
имена. Генератор `python -m lab3.dataset_v2` также не перезаписывает замороженные данные.
Используется тот же scorer v1; `evaluate_v2` меняет только пути датасета и результатов.
Исходные веса v1 загружаются как обучаемый адаптер; оптимизатор создаётся заново.
Параметры: NF4, LoRA r=8/alpha=16, batch=1, accumulation=8, 80 шагов, lr=1e-4.
Никакая новая метрика не заявляется до завершения соответствующего прогона.

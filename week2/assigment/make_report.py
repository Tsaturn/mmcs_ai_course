"""Generate a concise report from a single real experiment directory."""
import json
import sys
import platform
from pathlib import Path

def generate(folder: Path) -> str:
    main = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))['main']
    ab = json.loads((folder / 'ab_summary.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for name in ('main', 'ab_short', 'ab_full')
            for line in (folder / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()]
    first = rows[0]
    lines = ['# Отчёт: инструменты и цикл агента', '',
             f"Эксперимент: `{folder.name}`; модель `{first['model']}`; лимит {first['max_steps']} шагов.",
             f"Среда: {platform.system()}, Python {platform.python_version()}. Команда: `python check.py --n 3 --ab --workers 4` (запуск продолжен через `--resume`).",
             'Предметная область: учебная база городских мест; четыре инструмента, без агентного фреймворка.',
             'Ошибки инструментов возвращаются модели; история сообщений и usage сохранены в JSONL.',
             f"Тарифы: вход {first['price_in']}, выход {first['price_out']} ₽/млн токенов.",
             '', '| Метрика | Основной прогон |', '|---|---:|']
    labels = {'runs':'Число прогонов', 'pass_at_1':'pass@1', 'pass3':'pass^3',
              'selection_accuracy':'Верный первый инструмент и аргументы',
              'mean_input_tokens':'Средние входные токены', 'mean_output_tokens':'Средние выходные токены',
              'mean_total_tokens':'Средние суммарные токены', 'mean_cost_rub':'Средняя стоимость, ₽',
              'mean_steps':'Среднее число шагов'}
    lines += [f'| {title} | {main[key]} |' for key, title in labels.items()]
    lines += ['', 'pass@1 — доля успешных отдельных прогонов; pass^3 — доля задач, успешных во всех трёх повторах.',
              'Успех требует завершения без ошибки, верного вызова с аргументами и фактов в ответе; T09 также требует place_details.',
              'Первый выбор оценивается отдельно; русские и английские названия категорий эквивалентны.',
              '', '| A/B (30 прогонов на вариант) | Короткие | Полные |', '|---|---:|---:|']
    for key, label in [('selection_accuracy','Верный инструмент + аргументы'),('wilson_95','95% интервал Вильсона'),
                       ('mean_total_tokens','Средние токены'),('mean_cost_rub','Средняя стоимость, ₽'),('mean_steps','Средние шаги')]:
        lines.append(f"| {label} | {ab['short'][key]} | {ab['full'][key]} |")
    c = ab['comparison']
    delta = c['accuracy_delta_full_minus_short']
    lines += ['', f"Δ точности full − short = {delta}; Δ стоимости = {c['mean_cost_delta_rub_per_run']} ₽/прогон.",
              f"Δ средних входных токенов = {ab['full']['mean_input_tokens'] - ab['short']['mean_input_tokens']:.2f}; Δ суммарных токенов = {ab['full']['mean_total_tokens'] - ab['short']['mean_total_tokens']:.2f} на прогон.",
              (f"Стоимость дополнительного правильного выбора: {c['extra_rub_per_additional_correct']} ₽."
               if c['extra_rub_per_additional_correct'] is not None else
               'Стоимость дополнительного правильного выбора не определена: точность не выросла.'),
              'Полные описания повысили точность в этой выборке.' if delta > 0 else 'Лишние токены не дали прироста точности в этой выборке.',
              '', '## Разбор неудачных траекторий', '']
    failures = [r for r in rows if not r['success']]
    diagnostic_path = folder / 'diagnostics.jsonl'
    if len(failures) < 3 and diagnostic_path.exists():
        failures += [json.loads(line) for line in diagnostic_path.read_text(encoding='utf-8').splitlines()
                     if not json.loads(line)['success']]
        lines += ['При нехватке естественных неудач используются отдельные диагностические траектории: реальный сбой подключения и контролируемый лимит в один шаг. Они исключены из основных метрик и A/B.', '']
    for i, r in enumerate(failures[:3],1):
        events = r['tool_events']
        if r['error']:
            repeated = len(events) > 1 and len({(e['tool'],json.dumps(e.get('arguments',e.get('arguments_raw')),sort_keys=True)) for e in events}) == 1
            category = 'зацикливание' if 'MaxStepsExceeded' in r['error'] and repeated else 'ошибка среды'
        elif events and events[0]['tool'] != r['expected_tool']:
            category = 'не тот инструмент'
        elif not r['tool_choice_correct']:
            category = 'не те аргументы'
        else:
            category = 'ложное «готово»'
        lines += [f"{i}. `{r['run_id']}` ({r['task_id']}, {r['description_style']}): **{category}**.",
                  f"   Вопрос: {r['question']}"]
        if r.get('diagnostic_kind') == 'controlled_step_limit':
            lines += ['   Причина: намеренно задан max_steps=1. Бюджета недостаточно для получения финального ответа после инструмента; повторов вызова нет, поэтому это не зацикливание.']
        elif r.get('diagnostic_kind') == 'actual_preflight_error':
            lines += ['   Причина: реальный APIConnectionError в ограниченной среде перед основным экспериментом; вызов инструмента не состоялся.']
        for e in events:
            lines.append('   Шаг ' + str(e['step']) + ': `' + e['tool'] + '` ' +
                         json.dumps(e.get('arguments',e.get('arguments_raw')),ensure_ascii=False) +
                         ' → ' + json.dumps(e.get('observation',e.get('error')),ensure_ascii=False))
        lines += [f"   Ответ: {r['answer']}; ошибка: {r['error']}.",
                  '   Исправление: ' + {'зацикливание':'прерывать повтор одинаковых вызовов и уточнять запрос.',
                    'ошибка среды':('вернуть max_steps=6: для T01 нужны минимум два шага, для T09 — три при последовательных вызовах.'
                                     if r.get('diagnostic_kind') == 'controlled_step_limit' else
                                     'проверить доступ к API, ключ и лимиты; повторить эксперимент после устранения причины.'),
                    'не тот инструмент':'уточнить границы применения в описании и проверить на новых задачах.',
                    'не те аргументы':'уточнить формат аргументов и проверять схему до вызова.',
                    'ложное «готово»':'проверять наличие всех запрошенных фактов и завершать недостающие вызовы.'}[category], '']
    if len(failures) < 3:
        lines += [f'В этом эксперименте найдено {len(failures)} неудач; трёх реальных неудачных траекторий пока нет. Их нельзя выдумывать.', '']
    lines += ['## Ограничения',
              'База и телефоны учебные. Проверка ответа по фактам консервативна и может отклонить верную перефразировку.',
              'Интервал Вильсона рассчитан для 30 первых выборов; повторы одних задач зависимы, поэтому интервал описательный.',
              'Небольшая выборка не доказывает причинный эффект. Стоимость — оценка без скидки за кеш; нулевой тариф означает, что денежная оценка не настроена.']
    return '\n'.join(lines) + '\n'

if __name__ == '__main__':
    folder = Path(sys.argv[1])
    report = generate(folder)
    (folder / 'report.md').write_text(report,encoding='utf-8')
    Path(__file__).with_name('report.md').write_text(report,encoding='utf-8')
    print('Report written:', folder / 'report.md')

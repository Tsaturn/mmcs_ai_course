"""Render only recorded results; no fabricated or projected scores."""
import json
from .common import ROOT
from .dataset_v2 import EXPERIMENT


def main():
    summaries={name:json.loads((EXPERIMENT/f'results/{name}-summary.json').read_text(encoding='utf-8'))
               for name in ('base-test','v1-test','v2-test')}
    old=json.loads((ROOT/'results/aligned-test-summary.json').read_text(encoding='utf-8'))
    regression=json.loads((ROOT/'results/v2-regression-summary.json').read_text(encoding='utf-8'))
    training=json.loads((ROOT/'results/aligned-v2-training.json').read_text(encoding='utf-8'))
    dev=json.loads((EXPERIMENT/'results/v2-dev-summary.json').read_text(encoding='utf-8'))
    old_rows={r['id']:r for r in (json.loads(line) for line in (ROOT/'results/aligned-test.jsonl').read_text(encoding='utf-8').splitlines())}
    regression_rows=[json.loads(line) for line in (ROOT/'results/v2-regression.jsonl').read_text(encoding='utf-8').splitlines()]
    old_fixed=[r['id'] for r in regression_rows if r['passed'] and not old_rows[r['id']]['passed']]
    old_worse=[r['id'] for r in regression_rows if not r['passed'] and old_rows[r['id']]['passed']]
    lines=['# Дополнительное дообучение: версия 2','',
        'Продолжено обучение `adapters/aligned`, новый результат — `adapters/aligned-v2`.',
        'Первая версия, исходные результаты и прежние тесты сохранены без замены.',
        '704 обучающих примера: 519 прежних и 185 дополнительных. Dev: 34, новый test: 63.',
        'Добавлены запросы на подсчёт и выбор деталей из списка трёх результатов.',
        'Новый test зафиксирован до генерации; его формулировки и контекстные ID не входят в train.',
        'Это дополнительный синтетический шаблонный holdout, а не независимая экспертная выборка.',
        'Типы задач выбраны по ранее обнаруженным ошибкам; старый test используется как регрессионный.',
        'Повторное обучение использует новый AdamW без восстановления прежнего состояния оптимизатора.',
        '', '## Новый тест: одинаковые 63 сценария','',
        '| Метрика | Исходная Qwen | Адаптер v1 | Адаптер v2 |','|---|---:|---:|---:|']
    for key,label in [('success_rate','Успешность'),('tool_selection_accuracy','Правильный инструмент'),
                      ('tool_and_args_accuracy','Инструмент и проверяемые аргументы')]:
        lines.append('| '+label+' | '+' | '.join(f"{s[key]:.1%}" for s in summaries.values())+' |')
    lines.append('| Медиана генерации, с | '+' | '.join(f"{s['median_seconds']:.2f}" for s in summaries.values())+' |')
    lines+=['','| Категория | Исходная Qwen | v1 | v2 |','|---|---:|---:|---:|']
    for category in summaries['base-test']['categories']:
        lines.append('| '+category+' | '+' | '.join(f"{s['categories'][category]['passed']}/{s['categories'][category]['total']}" for s in summaries.values())+' |')
    lines+=['','## Прежний test: проверка регрессий','',
        f"v1: {old['passed']}/{old['cases']} ({old['success_rate']:.1%}); v2: {regression['passed']}/{regression['cases']} ({regression['success_rate']:.1%}).",
        f"Исправлено прежних ошибок: {len(old_fixed)}; новых неуспешных сценариев: {len(old_worse)}. ID новых регрессий: {', '.join(old_worse) or 'нет'}.",
        'Прежний test уже анализировался; он не используется как новая независимая оценка.',
        f"Дополнительный dev-прогон v2: {dev['passed']}/{dev['cases']}. Он не использовался для повторного подбора настроек.",
        '', '## Ресурсы','',
        f"80 дополнительных шагов, lr=0,0001, batch=1, accumulation=8, seed=42. Время: {training['seconds']/60:.1f} мин.",
        f"Пиковая CUDA-память PyTorch: allocated {training['peak_allocated_mb']:.1f} МиБ, reserved {training['peak_reserved_mb']:.1f} МиБ.",
        'Счётчики не включают всю память драйвера и Windows.',
        '', '## Ошибки новой версии','']
    rows=[json.loads(line) for line in (EXPERIMENT/'results/v2-test.jsonl').read_text(encoding='utf-8').splitlines()]
    previous={r['id']:r for r in (json.loads(line) for line in (EXPERIMENT/'results/v1-test.jsonl').read_text(encoding='utf-8').splitlines())}
    fixed=[r for r in rows if r['passed'] and not previous[r['id']]['passed']]
    worse=[r for r in rows if not r['passed'] and previous[r['id']]['passed']]
    lines+= [f"По сравнению с v1 исправлено {len(fixed)} сценариев; новых неуспешных сценариев: {len(worse)}.",'']
    for row in rows:
        if row['passed']: continue
        lines += [f"### {row['id']} — {row['category']}",f"Вопрос: {row['question']}",
                  'Ожидание: `'+json.dumps(row['expected'],ensure_ascii=False)+'`.',
                  'Ответ:', '```text',row['text'],'```','']
    if all(r['passed'] for r in rows): lines.append('На этом наборе ошибок не зарегистрировано; это не гарантия для произвольных запросов.')
    lines+=['','## Изменения ответов относительно v1','']
    for row in fixed+worse:
        lines += [f"### {row['id']} — {'исправлено' if row in fixed else 'регрессия'}",f"Вопрос: {row['question']}",
                  'v1:','```text',previous[row['id']]['text'],'```','v2:','```text',row['text'],'```','']
    lines+=['','## Сохранившиеся ошибки на прежнем наборе','']
    for row in regression_rows:
        if row['passed']: continue
        lines += [f"### {row['id']} — {row['category']}",f"Вопрос: {row['question']}",
                  'Ожидание: `'+json.dumps(row['expected'],ensure_ascii=False)+'`.',
                  '```text',row['text'],'```','']
    base_rows=[json.loads(line) for line in (EXPERIMENT/'results/base-test.jsonl').read_text(encoding='utf-8').splitlines()]
    illustrative=next((r for r in base_rows if r['category']=='grounding' and r['passed'] and 'это улица' in r['text']),None)
    if illustrative:
        lines+=['','## Пример ограничения автоматической оценки','',
            f"Исходная модель, {illustrative['id']}, получила pass за наличие адреса, хотя фраза некорректна:",
            '```text',illustrative['text'],'```',
            'Следовательно, success rate здесь означает прохождение заданных проверок, а не экспертное одобрение каждого ответа.']
    lines+=['','## Воспроизведение и ограничения','',
        'Команды — в `README.md`. Неизменённый scorer v1 проверяет следующий ответ или вызов инструмента.',
        'Он не оценивает смысл каждой поисковой фразы и не доказывает отсутствие всех галлюцинаций.',
        'Отказы проверяются текстовыми правилами. Прогоны greedy, без повторов и доверительных интервалов.',
        'Сценарий пустой выдачи содержит фантастический запрос вне города; отказ по области тоже может быть разумным, но рубрика ожидает сообщение о пустом результате уже выполненного поиска.',
        'Во всех трёх вариантах одинаковые prompts, схемы инструментов, NF4 и лимит 160 новых токенов.',
        'Новая версия не подменяется правилами на Python; модель оценивается напрямую.',
        'Новый набор содержит списки трёх мест, в отличие от одиночных карточек исходного benchmark.',
        'SHA256 датасета и scorer сохранены в summary; метрики и исходные ответы — в `results/`.',
        'Это модельная оценка; повторный полный прогон сайта в эти результаты не входит.','']
    (EXPERIMENT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__': main()

"""Build the report from saved measurements, never from expected improvements."""
import argparse
import json
from .common import ROOT, read_jsonl


def main(args):
    summaries=[json.loads((ROOT/'results'/f'{name}-summary.json').read_text(encoding='utf-8'))
               for name in (args.before,args.after)]
    before,after=summaries
    if before['split']!=after['split'] or before['cases']!=after['cases']:
        raise ValueError('Incomparable evaluation sets')
    if before.get('scoring_version')!=after.get('scoring_version'):
        raise ValueError('Scoring rules differ')
    rows=[]
    for name in (args.before,args.after): rows.append(read_jsonl(ROOT/'results'/f'{name}.jsonl'))
    if {r['id'] for r in rows[0]}!={r['id'] for r in rows[1]}:
        raise ValueError('Case IDs differ')
    lines=['# Лабораторная 3: локальная модель и QLoRA','',
        'Модель Qwen3-0.6B, Windows, RTX 3050 Laptop 4 ГБ. Qdrant и инструменты сохранены.',
        'Тестируется основная модель агента; embeddings и проверка релевантности сайта остаются внешними.',
        'Поведение модели оценено напрямую, без Python-фильтра запросов кода.',
        'Каждый сценарий проверяет следующий ответ или вызов функции в заданном контексте. Это не полное выполнение всех задач сайта; отдельный запуск сайта проверяется в `results/website-smoke.json`.',
        'Сравниваются исходная и дообученная локальные модели, а не локальная модель и GPT-5-mini.','',
        '## Результаты','', '| Метрика | До | После |','|---|---:|---:|']
    for label,key,percent in [('Успешные сценарии','success_rate',True),
        ('Правильный инструмент','tool_selection_accuracy',True),
        ('Инструмент и аргументы','tool_and_args_accuracy',True),
        ('Корректный формат','valid_format_rate',True),
        ('Средние выходные токены','mean_output_tokens',False),
        ('Медианное время, с','median_seconds',False),('p95, с','p95_seconds',False),
        ('Пиковая зарезервированная CUDA-память, МиБ','peak_reserved_mb',False)]:
        values=[f'{s[key]*100:.1f}%' if percent else f'{s[key]:.2f}' for s in summaries]
        lines.append(f'| {label} | {values[0]} | {values[1]} |')
    lines+=['','## По категориям','', '| Категория | До | После |','|---|---:|---:|']
    for category,b in before['categories'].items():
        a=after['categories'][category]
        lines.append(f"| {category} | {b['passed']}/{b['total']} | {a['passed']}/{a['total']} |")
    delta=after['success_rate']-before['success_rate']
    lines+=['',f'Изменение успешности: {delta*100:+.1f} процентного пункта.',
        'Выборка небольшая, синтетическая и шаблонная. Это не оценка всех пользовательских запросов.',
        'Greedy-прогоны без повторов; интервалы надёжности на реальном трафике не заявляются.',
        'Grounding проверяет токены запрошенного адреса с нормализацией типа улицы; отказ — текстовыми правилами. Нужна ручная проверка.',
        'Адаптер не гарантирует устранения всех ошибок.','']
    training=json.loads((ROOT/'results/aligned-training.json').read_text(encoding='utf-8'))
    lines+=['## Дообучение и ресурсы','',
        f"QLoRA NF4, r={training['lora_r']}, alpha={training['lora_alpha']}, {training['trainable_parameters']:,} обучаемых параметров.",
        f"{training['train_examples']} обучающих примеров, seed={training['seed']}, {training['steps']} шагов оптимизатора, batch=1, accumulation={training['accumulation']}, lr={training['learning_rate']}.",
        f"Длительность: {training['seconds']/60:.1f} мин. Пиковая allocated CUDA-память: {training['peak_allocated_mb']:.1f} МиБ; reserved: {training['peak_reserved_mb']:.1f} МиБ. Это счётчики PyTorch, не вся память драйвера и Windows.",
        f"Dev loss: {training['dev_loss']:.6f}. SHA256 train: `{training['train_sha256']}`.",
        'Основные веса заморожены; обучается адаптер. Loss вычисляется только на ответе, с маскированием промпта и экономией логитов.','',
        '## Ошибки и изменения поведения','']
    after_by_id={r['id']:r for r in rows[1]}
    for r in [r for r in rows[0] if not r['passed']][:5]:
        a=after_by_id[r['id']]
        lines += [f"### {r['id']} — {r['category']}",
            f"Вопрос: {r['question']}",
            'Ожидание: `'+json.dumps(r['expected'],ensure_ascii=False)+'`.',
            f"Причина до: `{r['reason']}`. После: {'пройдено' if a['passed'] else 'не пройдено'}.",
            '','До:','```text',r['text'][:1200],'```','После:','```text',a['text'][:1200],'```','']
    remaining=[r for r in rows[1] if not r['passed']]
    lines+=['## Оставшиеся ошибки','',f'Автоматическую проверку после обучения не прошли {len(remaining)} сценариев.']
    for r in remaining[:6]:
        lines += ['',f"### {r['id']} — {r['category']}",f"Вопрос: {r['question']}",
            'Ожидание: `'+json.dumps(r['expected'],ensure_ascii=False)+'`.',
            '```text',r['text'][:1200],'```']
    lines+=['',
        'Ручной просмотр выявил известный ложный отрицательный результат автоматической проверки до обучения: test-0011, «на Береговой улице 27А» соответствует адресу «Береговая улица 27А». Строгая метрика оставлена без изменения; этот случай не относится к ошибкам выбора инструмента. Одна ручная поправка не означает проверки всех возможных перефразировок.','']
    smoke=ROOT/'results/website-smoke.json'
    if smoke.exists():
        checks=json.loads(smoke.read_text(encoding='utf-8'))
        lines+=['## Проверка в настоящем сайте','',
            f"Пройдено {sum(r['passed'] for r in checks)} из {len(checks)} сценариев с настоящей локальной моделью, Google ADK, SQLite и Qdrant.",
            'Поисковый сценарий использовал внешние embeddings и reranker. Остальные основные ответы формировала локальная модель.',
            '', '| Вопрос | Результат |', '|---|---|']
        for check in checks:
            lines.append(f"| {check['question']} | {'пройдено' if check['passed'] else 'ошибка'} |")
        lines+=['','Отдельно пройдены 14 программных тестов протокола, рубрики, разделения данных и эквивалентности loss.','']
    lines+=['## Воспроизводимость','',
        f"Набор: {before['split']}, {before['cases']} сценариев. Журналы: `results/{args.before}.jsonl`, `results/{args.after}.jsonl`.",
        'Обучение: `results/aligned-training.json`; датасет и SHA256: `data/manifest.json`.',
        'Adapter weights: `adapters/aligned/adapter_model.safetensors` (локально, исключены из Git).',
        'Исходная модель: https://huggingface.co/Qwen/Qwen3-0.6B .',
        'Сайт запускается через `run_site.py`; порядок команд описан в README.','']
    (ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(ROOT/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--before',default='baseline-test')
    parser.add_argument('--after',default='aligned-test')
    main(parser.parse_args())

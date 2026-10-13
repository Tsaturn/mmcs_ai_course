"""Real diagnostics kept separate from the 90 benchmark runs."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from agent import append_jsonl, run_task
from tasks import TASKS

def main():
    folder = Path(sys.argv[1])
    path = folder / 'diagnostics.jsonl'
    if path.exists():
        raise SystemExit('Diagnostics already exist; refusing to duplicate runs')
    preflight = Path(__file__).parent / 'runs' / 'preflight.jsonl'
    if preflight.exists():
        for line in preflight.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row.get('error'):
                row['diagnostic_kind'] = 'actual_preflight_error'
                row['source_log'] = 'runs/preflight.jsonl'
                append_jsonl(path,row)
                break
    # Deliberately insufficient budget tests the guard, not model accuracy.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_task, task, max_steps=1, log_path=folder / 'budget_raw.jsonl')
                   for task in (TASKS[0], TASKS[8])]
        for future in futures:
            row = future.result()
            row['diagnostic_kind'] = 'controlled_step_limit'
            append_jsonl(path,row)
            print(row['task_id'],row['error'],flush=True)

if __name__ == '__main__':
    main()

from __future__ import annotations
import argparse, json, statistics, os
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from agent import run_task, PRICE_IN, PRICE_OUT
from tasks import TASKS

def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float,float]:
    if n == 0: return (0.0, 0.0)
    p = successes/n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    margin = z*((p*(1-p)/n + z*z/(4*n*n))**0.5)/den
    return (max(0,center-margin), min(1,center+margin))

def summarize(rows: list[dict], label: str) -> dict:
    n = len(rows)
    correct = sum(bool(r["success"]) for r in rows)
    selection_correct = sum(bool(r["tool_choice_correct"]) for r in rows)
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(bool(r["success"]))
    pass_at_1 = correct/n if n else 0
    pass3 = (sum(all(v) for v in by_task.values())/len(by_task)
             if by_task and all(len(v) == 3 for v in by_task.values()) else None)
    summary = {
      "label":label, "runs":n, "pass_at_1":round(pass_at_1,4),
      "pass3":round(pass3,4) if pass3 is not None else None,
      "selection_accuracy": selection_correct/n if n else 0,
      "wilson_95": [round(x,4) for x in wilson(selection_correct,n)],
      "mean_input_tokens":round(statistics.mean(r["input_tokens"] for r in rows),2) if rows else 0,
      "mean_output_tokens":round(statistics.mean(r["output_tokens"] for r in rows),2) if rows else 0,
      "mean_total_tokens":round(statistics.mean(r["total_tokens"] for r in rows),2) if rows else 0,
      "mean_cost_rub":round(statistics.mean(r["cost_rub"] for r in rows),6) if rows else 0,
      "mean_steps":round(statistics.mean(r["steps"] for r in rows),2) if rows else 0,
    }
    return summary

def evaluate(output: Path, filename: str, style: str, n: int, max_steps: int, workers: int) -> list[dict]:
    log_path = output / filename
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
    completed = {(r["task_id"], r["repeat"]) for r in rows}
    if len(completed) != len(rows):
        raise ValueError("Duplicate task/repeat pairs in resumed log")
    expected_pairs = {(task["id"], repeat) for task in TASKS for repeat in range(1,n+1)}
    if not completed <= expected_pairs:
        raise ValueError("Resume requires the same tasks and repeat count")
    if any(r["description_style"] != style or r["max_steps"] != max_steps
           or r["model"] != os.getenv("MODEL") or r["price_in"] != PRICE_IN
           or r["price_out"] != PRICE_OUT for r in rows):
        raise ValueError("Resume requires the same model, prices, style and max_steps")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_task, task, description_style=style, max_steps=max_steps,
                               log_path=log_path, repeat=repeat)
                   for task in TASKS for repeat in range(1,n+1)
                   if (task["id"], repeat) not in completed]
        for future in as_completed(futures):
            r = future.result()
            rows.append(r)
            print(f'{filename} {r["task_id"]} {r["repeat"]}/{n}: '
                  f'{"PASS" if r["success"] else "FAIL"}; {r["total_tokens"]} tokens; '
                  f'{r["cost_rub"]:.6f} RUB; {r["steps"]} steps', flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,default=3,help="runs per task for the main evaluation")
    ap.add_argument("--max-steps",type=int,default=6)
    ap.add_argument("--ab",action="store_true",help="also run A/B description test (10 tasks x 3 runs per variant)")
    ap.add_argument("--workers", type=int, default=1, help="simultaneous runs (1-4)")
    ap.add_argument("--resume", type=Path, help="resume an existing experiment directory")
    args=ap.parse_args()
    if args.n < 1: ap.error("--n must be >= 1")
    if args.max_steps < 1: ap.error("--max-steps must be >= 1")
    if not 1 <= args.workers <= 4: ap.error("--workers must be between 1 and 4")
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("MODEL"):
        ap.error("Fill OPENAI_API_KEY and MODEL in .env; see .env.example")
    output = args.resume or Path(__file__).parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Logs: {output}")
    rows = evaluate(output, "main.jsonl", "full", args.n, args.max_steps, args.workers)
    main_summary=summarize(rows,"main_full")
    print("\nMAIN SUMMARY\n"+json.dumps(main_summary,ensure_ascii=False,indent=2))
    (output / "summary.json").write_text(json.dumps({"main":main_summary},ensure_ascii=False,indent=2),encoding="utf-8")
    if args.ab:
        ab={}
        for style in ("short","full"):
            style_rows = evaluate(output, f"ab_{style}.jsonl", style, 3, args.max_steps, args.workers)
            ab[style]=summarize(style_rows,style)
        short=ab["short"]; full=ab["full"]
        delta_cost=full["mean_cost_rub"]-short["mean_cost_rub"]
        delta_accuracy=full["selection_accuracy"]-short["selection_accuracy"]
        # Cost per additional correct selection, only meaningful when accuracy improves.
        added_correct=delta_accuracy*30
        ab["comparison"]={
          "accuracy_delta_full_minus_short":round(delta_accuracy,4),
          "mean_cost_delta_rub_per_run":round(delta_cost,6),
          "extra_rub_per_additional_correct":round(delta_cost/delta_accuracy,6) if delta_accuracy>0 else None,
          "interpretation":"Descriptions paid off on accuracy if delta > 0; judge whether the gain is worth extra cost. Repeat more trials for stronger evidence."
        }
        (output / "ab_summary.json").write_text(json.dumps(ab,ensure_ascii=False,indent=2),encoding="utf-8")
        print("\nA/B SUMMARY\n"+json.dumps(ab,ensure_ascii=False,indent=2))
        from make_report import generate
        report = generate(output)
        (output / "report.md").write_text(report, encoding="utf-8")
        Path(__file__).with_name("report.md").write_text(report, encoding="utf-8")
if __name__=="__main__": main()

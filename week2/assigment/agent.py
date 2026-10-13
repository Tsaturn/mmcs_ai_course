"""A small tool-calling loop without an agent framework."""
from __future__ import annotations
import json
import os
import time
import uuid
import re
import threading
from pathlib import Path
from typing import Any
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOL_IMPLS, tool_catalog

load_dotenv(Path(__file__).with_name(".env"))

PRICE_IN = float(os.getenv("PRICE_IN_RUB_PER_MILLION", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUT_RUB_PER_MILLION", "0"))
LOG_LOCK = threading.Lock()

def client() -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": os.getenv("OPENAI_API_KEY", "local")}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs, timeout=60, max_retries=1)

def rub_cost(input_tokens: int, output_tokens: int) -> float:
    return round(input_tokens / 1_000_000 * PRICE_IN +
                 output_tokens / 1_000_000 * PRICE_OUT, 6)

def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with LOG_LOCK:
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

def run_task(task: dict[str, Any], *, description_style: str = "full",
             max_steps: int = 6, log_path: str | Path = "runs/trajectories.jsonl",
             model: str | None = None, repeat: int = 1,
             client_obj: Any = None) -> dict[str, Any]:
    """Run one task. Tool errors become observations; loop always has a hard step limit."""
    model = model or os.getenv("MODEL", "gpt-4o-mini")
    run_id = str(uuid.uuid4())
    started = time.time()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content":
         "You are a tool-using assistant for a small city-place database. "
         "Choose the most suitable tool and provide valid arguments. "
         "Use tool results as evidence. Do not invent database facts. "
         "If a tool fails, treat its error message as an observation and recover if possible. "
         "When enough information is available, give a concise answer."},
        {"role": "user", "content": task["question"]},
    ]
    total_in = total_out = steps = 0
    tool_events: list[dict[str, Any]] = []
    final_text = ""
    error = None
    schemas = tool_catalog(description_style)
    try:
        client_obj = client_obj or client()
        for step in range(1, max_steps + 1):
            steps = step
            response = client_obj.chat.completions.create(
                model=model,
                messages=messages,
                tools=schemas,
                tool_choice="auto",
                **({"reasoning_effort": "low", "max_completion_tokens": 2048}
                   if model.startswith("gpt-5") else {"temperature": 0}),
            )
            usage = response.usage
            if usage:
                total_in += usage.prompt_tokens or 0
                total_out += usage.completion_tokens or 0
            msg = response.choices[0].message
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)
            if not msg.tool_calls:
                final_text = msg.content or ""
                break
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if name not in TOOL_IMPLS:
                        raise ValueError(f"Unknown tool: {name}")
                    result = TOOL_IMPLS[name](**args)
                    observation = json.dumps({"ok": True, "result": result}, ensure_ascii=False)
                    tool_events.append({"step": step, "tool": name, "arguments": args,
                                        "ok": True, "observation": result})
                except Exception as exc:  # error is deliberately returned to the model
                    observation = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                    tool_events.append({"step": step, "tool": name, "arguments_raw": tc.function.arguments,
                                        "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": observation})
        else:
            error = f"MaxStepsExceeded: reached max_steps={max_steps}"
            final_text = "Stopped: maximum tool-loop steps reached."
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        final_text = f"Run failed: {error}"
    result = {
        "run_id": run_id, "task_id": task["id"], "question": task["question"],
        "repeat": repeat, "model": model, "max_steps": max_steps,
        "messages": messages, "price_in": PRICE_IN, "price_out": PRICE_OUT,
        "expected_tool": task["expected_tool"], "expected_arguments": task["expected_arguments"],
        "description_style": description_style, "answer": final_text,
        "steps": steps, "tool_events": tool_events, "error": error,
        "input_tokens": total_in, "output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "cost_rub": rub_cost(total_in, total_out),
        "duration_s": round(time.time() - started, 3),
    }
    result["tool_choice_correct"] = bool(tool_events and tool_events[0].get("ok") and
        tool_events[0].get("tool") == task["expected_tool"] and
        _args_match(tool_events[0].get("arguments", {}), task["expected_arguments"]))
    result["success"] = bool(not error and _answer_matches(task["id"], final_text)
                             and any(e.get("ok") and e["tool"] == task["expected_tool"]
                                     and _args_match(e.get("arguments", {}), task["expected_arguments"])
                                     for e in tool_events)
                             and (task["id"] != "T09" or any(
                                 e["tool"] == "place_details" and e.get("ok")
                                 and e.get("arguments", {}).get("place_id") in (1, 2)
                                 for e in tool_events)))
    append_jsonl(log_path, result)
    return result

def _answer_matches(task_id: str, text: str) -> bool:
    """Conservative deterministic check of database facts in the final answer."""
    text = re.sub(r'[«»"“”„]', '', text.lower())
    text = re.sub(r'\s+', ' ', text)
    expected = {"T01": "2", "T02": "аптека здоровье", "T03": "кафе утро",
                "T04": "1", "T05": "парк горького", "T06": "аптека плюс",
                "T07": "1", "T08": "кафе утро", "T10": "музей города"}
    if task_id == "T09":
        return (("аптека здоровье" in text and "000-0001" in text and
                 any(s in text for s in ("24", "круглосуточ", "24/7"))) or
                ("аптека плюс" in text and "000-0002" in text and
                 any(s in text for s in ("не круглосуточ", "не работает круглосуточ", "не 24"))))
    value = expected[task_id]
    if value.isdigit():
        return bool(re.search(r"\b" + value + r"\b", text) or
                    ("две" if value == "2" else "один") in text or
                    ("два" if value == "2" else "одна") in text)
    return value in text

def _args_match(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    actual = dict(actual)
    if "kind" in actual:
        from tools import _kind
        try:
            actual["kind"] = _kind(actual["kind"])
        except ValueError:
            return False
    return all(actual.get(k) == v for k, v in expected.items())

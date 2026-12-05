"""Per-turn accounting, including OpenAI calls outside the ADK runner."""
from contextvars import ContextVar
from contextlib import contextmanager

current = ContextVar('turn_metrics', default=None)


def record_usage(component, input_tokens=0, output_tokens=0):
    metrics = current.get()
    if metrics is not None:
        metrics['usage'].append({'component': component, 'input': input_tokens, 'output': output_tokens})


@contextmanager
def observe(turn_id):
    metrics = {'usage': [], 'turn_id': turn_id}
    token = current.set(metrics)
    try:
        yield metrics
    finally:
        current.reset(token)


def cost(usage, settings):
    if not usage:
        return None
    total = 0.0
    for row in usage:
        rate_in = settings.embedding_price if row['component'] == 'embedding' else settings.input_price
        rate_out = 0 if row['component'] == 'embedding' else settings.output_price
        if (row['input'] and rate_in <= 0) or (row['output'] and rate_out <= 0):
            return None
        total += (row['input'] * rate_in + row['output'] * rate_out) / 1_000_000
    return total

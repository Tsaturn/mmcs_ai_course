import json
from lab3.common import ROOT, read_jsonl
from lab3.dataset_v2 import EXPERIMENT, prompt_key, fixture_ids
from lab3.evaluate import score


def test_v2_holdout_and_replay():
    rows={s:read_jsonl(EXPERIMENT/f'data/{s}.jsonl') for s in ('train','dev','test')}
    prompts={s:{prompt_key(r) for r in rs} for s,rs in rows.items()}
    assert all(len(prompts[s])==len(rows[s]) for s in rows)
    assert not prompts['train']&prompts['dev']
    assert not prompts['train']&prompts['test']
    assert not prompts['dev']&prompts['test']
    assert {prompt_key(r) for r in read_jsonl(ROOT/'data/train.jsonl')}<=prompts['train']
    assert not {prompt_key(r) for r in read_jsonl(ROOT/'data/test.jsonl')}&prompts['train']
    assert not fixture_ids(rows['train'])&fixture_ids(rows['dev'])
    assert not fixture_ids(rows['train'])&fixture_ids(rows['test'])


def test_v2_context_targets_real_result_and_gold_calls_pass():
    for split in ('train','dev','test'):
        for row in read_jsonl(EXPERIMENT/f'data/{split}.jsonl'):
            answer=row['messages'][-1]
            calls=answer.get('tool_calls',[])
            if calls:
                f=calls[0]['function']
                raw='<tool_call>'+json.dumps({'name':f['name'],'arguments':json.loads(f['arguments'])})+'</tool_call>'
                assert score(row,raw)['passed'],row['id']
            if row['category']=='context':
                assert row['expected']['args']['place_id'] in fixture_ids([row])

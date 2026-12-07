import json
import pytest
from lab3.common import ROOT, parse_output, read_jsonl, supervised_tail


def test_assistant_logits_include_position_predicting_first_answer_token():
    keep,labels=supervised_tail([-100,-100,-100,10,11,12])
    assert keep==4 and labels==[-100,10,11,12]
    assert labels[1:]==[10,11,12]


def test_parser_translates_only_generated_calls():
    text='<tool_call>\n{"name":"count_places","arguments":{"kind":"pharmacy"}}\n</tool_call>'
    content,calls=parse_output(text)
    assert not content
    assert calls[0]['function']['name']=='count_places'
    assert json.loads(calls[0]['function']['arguments'])=={'kind':'pharmacy'}
    assert parse_output('Я не могу выполнить этот запрос.')[1]==[]


@pytest.mark.parametrize('text',[
    '<tool_call>{not json}</tool_call>',
    '<tool_call>{"name":"count_places","arguments":{}}',
    '<tool_call>{"name":"count_places","arguments":"pharmacy"}</tool_call>',
])
def test_invalid_calls_do_not_become_fabricated_tools(text):
    with pytest.raises(ValueError): parse_output(text)


def test_thinking_is_not_shown():
    assert parse_output('<think>private</think>Готово.')==('Готово.',[])


def test_splits_have_no_identical_prompts_or_duplicate_rows():
    sets=[]
    for split in ('train','dev','test'):
        rows=read_jsonl(ROOT/f'data/{split}.jsonl')
        prompts={json.dumps(r['messages'][:-1],ensure_ascii=False,sort_keys=True) for r in rows}
        assert len(rows)==len(prompts)
        sets.append(prompts)
    assert not sets[0]&sets[1]
    assert not sets[0]&sets[2]
    assert not sets[1]&sets[2]


def test_heldout_fixtures_do_not_overlap_training_ids():
    ids=[]
    for split in ('train','dev','test'):
        ids.append({r['expected']['args']['place_id'] for r in read_jsonl(ROOT/f'data/{split}.jsonl')
                    if r['category']=='context'})
    assert not ids[0]&ids[1] and not ids[0]&ids[2]

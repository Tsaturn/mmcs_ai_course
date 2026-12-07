"""Re-evaluate saved raw outputs under a stated rubric, without rerunning a model."""
import argparse
import json
import statistics
from .common import ROOT, read_jsonl, write_json
from .evaluate import score


def main(args):
    summary=json.loads((ROOT/'results'/f'{args.source}-summary.json').read_text(encoding='utf-8'))
    cases={r['id']:r for r in read_jsonl(ROOT/f"data/{summary['split']}.jsonl")}
    rows=read_jsonl(ROOT/'results'/f'{args.source}.jsonl')
    target=ROOT/'results'/f'{args.name}.jsonl'
    if target.exists(): raise FileExistsError(target)
    for row in rows: row.update(score(cases[row['id']],row['text']))
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    tools=[r for r in rows if r['expected']['type']=='tool']
    summary.update(name=args.name,scoring_version='v2-address-tokens',rescored_from=args.source,
        new_inference=False,passed=sum(r['passed'] for r in rows),
        success_rate=statistics.mean(r['passed'] for r in rows),
        tool_selection_accuracy=statistics.mean(r['correct_tool'] for r in tools),
        tool_and_args_accuracy=statistics.mean(r['passed'] for r in tools),
        valid_format_rate=statistics.mean(r['valid_format'] for r in rows),
        categories={c:{'passed':sum(r['passed'] for r in rows if r['category']==c),
                       'total':sum(r['category']==c for r in rows)} for c in sorted({r['category'] for r in rows})})
    write_json(ROOT/'results'/f'{args.name}-summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--name',required=True)
    main(p.parse_args())

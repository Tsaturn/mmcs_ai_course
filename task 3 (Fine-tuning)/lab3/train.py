"""Assistant-only QLoRA SFT with measured CUDA memory and a held-out dev loss."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from .common import ROOT, MODEL, TOOLS, read_jsonl, write_json, supervised_tail
from .runtime import LocalModel


def encode(local, rows, max_length):
    encoded=[]
    for row in rows:
        prompt=local.render(row['messages'][:-1],TOOLS,True)
        full=local.render(row['messages'],TOOLS,False)
        if not full.startswith(prompt):
            raise ValueError(f"Chat-template prefix mismatch: {row['id']}; do not train on wrong labels")
        prefix=local.tokenizer(prompt,add_special_tokens=False)['input_ids']
        tokens=local.tokenizer(full,add_special_tokens=False)['input_ids']
        if tokens[:len(prefix)]!=prefix:
            raise ValueError(f"Tokenizer prefix mismatch: {row['id']}")
        if len(tokens)>max_length:
            raise ValueError(f"{row['id']} has {len(tokens)} tokens > {max_length}; no silent truncation")
        labels=[-100]*len(prefix)+tokens[len(prefix):]
        assert any(x!=-100 for x in labels)
        encoded.append((tokens,labels))
    return encoded


def batch(item):
    keep,labels=supervised_tail(item[1])
    return {'input_ids':torch.tensor([item[0]],device='cuda'),
            'attention_mask':torch.ones((1,len(item[0])),dtype=torch.long,device='cuda'),
            'labels':torch.tensor([labels],device='cuda'),'logits_to_keep':keep}


def train(args):
    output=ROOT/'adapters'/args.name
    if output.exists():
        raise FileExistsError(f'{output} already exists; choose a new adapter name')
    data_dir=Path(args.data_dir) if args.data_dir else ROOT/'data'
    torch.manual_seed(42);random.seed(42)
    local=LocalModel(train=True)
    model=prepare_model_for_kbit_training(local.model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False})
    if args.init_adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,args.init_adapter,is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
            target_modules=['q_proj','k_proj','v_proj','o_proj'],bias='none',task_type='CAUSAL_LM'))
    model.config.use_cache=False
    local.model=model
    rows=read_jsonl(data_dir/'train.jsonl')
    items=encode(local,rows,args.max_length)
    dev=encode(local,read_jsonl(data_dir/'dev.jsonl'),args.max_length)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    history=[]
    order=list(range(len(items)));random.shuffle(order)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(json.dumps({'train_examples':len(items),'dev_examples':len(dev),'trainable_parameters':trainable,
                      'max_sequence':max(len(x[0]) for x in items),'steps':args.steps}),flush=True)
    for step in range(1,args.steps+1):
        loss_total=0
        for micro in range(args.accumulation):
            index=((step-1)*args.accumulation+micro)%len(order)
            if index==0 and step>1: random.shuffle(order)
            with torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                loss=model(**batch(items[order[index]])).loss
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
            loss_total+=loss.item()
            (loss/args.accumulation).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        event={'step':step,'loss':round(loss_total/args.accumulation,5),
            'elapsed_s':round(time.perf_counter()-started,2),
            'peak_allocated_mb':round(torch.cuda.max_memory_allocated()/1024**2,1),
            'peak_reserved_mb':round(torch.cuda.max_memory_reserved()/1024**2,1)}
        history.append(event)
        print(json.dumps(event),flush=True)
        if step%20==0:
            model.save_pretrained(output/'checkpoint-latest',safe_serialization=True,save_embedding_layers=False)
            write_json(ROOT/'results'/f'{args.name}-progress.json',history)
    model.eval()
    with torch.inference_mode():
        losses=[]
        for item in dev:
            with torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                losses.append(model(**batch(item)).loss.item())
    model.save_pretrained(output,safe_serialization=True,save_embedding_layers=False)
    local.tokenizer.save_pretrained(output)
    write_json(ROOT/'results'/f'{args.name}-training.json',{
        'model':MODEL,'adapter':str(output.relative_to(ROOT)),'seed':42,'steps':args.steps,
        'accumulation':args.accumulation,'learning_rate':args.lr,'max_length':args.max_length,
        'quantization':'NF4 double quantization','lora_r':8,'lora_alpha':16,
        'assistant_only_logits':True,'model_revision':getattr(model.config,'_commit_hash',None),
        'trainable_parameters':trainable,'train_examples':len(items),'dev_loss':sum(losses)/len(losses),
        'train_sha256':hashlib.sha256((data_dir/'train.jsonl').read_bytes()).hexdigest(),
        'data_dir':str(data_dir),'init_adapter':args.init_adapter,
        'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
        'seconds':time.perf_counter()-started,'history':history,
        'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved_mb':torch.cuda.max_memory_reserved()/1024**2})
    print('Saved',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=80)
    parser.add_argument('--accumulation',type=int,default=8)
    parser.add_argument('--lr',type=float,default=2e-4)
    parser.add_argument('--max-length',type=int,default=2048)
    parser.add_argument('--name',default='aligned')
    parser.add_argument('--data-dir')
    parser.add_argument('--init-adapter')
    train(parser.parse_args())

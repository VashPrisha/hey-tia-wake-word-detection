"""Controlled internal-head fine-tuning with fixed encoder, norm, output affine, and calibration.

Uses existing training rows only; selects checkpoints on voice-disjoint development rows carved
from that training split. The published 8,485 comparison rows never select a checkpoint.
"""
import argparse
import copy
import math
import time
from collections import defaultdict
import torch.nn.functional as F
from .common import *
from .features import load_features
from .evaluation import windows, score_head, metrics, phrase

def dev_split(records):
    providers=defaultdict(set)
    for r in records: providers[r['provider']].add(r['voice_id'])
    dev=set()
    for provider,voices in providers.items():
        order=sorted(voices,key=lambda v:hashlib.sha256(f'{SEED}|{provider}|{v}'.encode()).hexdigest())
        dev.update((provider,v) for v in order[:max(1,round(len(order)*.2))])
    development=[i for i,r in enumerate(records) if (r['provider'],r['voice_id']) in dev]
    fit=sorted(set(range(len(records)))-set(development))
    return fit,development

def compact(m):
    return {k:v for k,v in m.items() if k in ['positive','negative','adversarial','speech','auroc',
        'azure|positive','livekit|positive','phrase|hey kia','phrase|hey chia','phrase|hey pia']}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--mode',choices=['fullstream','legacy_mask','fullstream_robust'],default='fullstream')
    args=parser.parse_args()
    runtime_setup()
    run=OUT/f'head_{args.mode}_s{args.steps}';run.mkdir(exist_ok=False)
    records,feat=load_features('train')
    robust=args.mode=='fullstream_robust'
    if robust:
        noisy_records,noisy_feat=load_features('train_noisy')
        assert all(a['id']==b['id'] and a['feature_offset']==b['feature_offset'] and a['feature_length']==b['feature_length'] for a,b in zip(records,noisy_records))
    fit,dev=dev_split(records)
    heldout,_=load_features('validation')
    assert not {records[i]['id'] for i in fit+dev}&{r['id'] for r in heldout}
    assert not {(records[i]['provider'],records[i]['voice_id']) for i in fit+dev}&{(r['provider'],r['voice_id']) for r in heldout}
    assert not {records[i]['audio_sha256'] for i in fit}&{r['audio_sha256'] for r in heldout}
    spec=dict(seed=SEED,steps=args.steps,mode=args.mode,source_checkpoint_sha256=sha(BASE/'checkpoints/standard_uncalibrated.pt'),
        fit_ids=[records[i]['id'] for i in fit],dev_ids=[records[i]['id'] for i in dev],
        excluded_evaluation_ids=[r['id'] for r in heldout],train_data='mixed_adapter_v2_conservative train only',
        frozen=['encoder','norm','head.out'],calibration_logit=CALIBRATION,calibration_temperature=TEMPERATURE,
        threshold=.5,lr=1e-4,weight_decay=.001,loss='per-clip top-three frame BCE; equal positive/confuser/speech group weights 0.5/0.4/0.1',
        selection='minimum dev adversarial FA subject to overall recall drop <= 2 points and each corpus <= 3 points',
        augmentation='50% deterministic noisy training cache, 50% original clean' if robust else 'none: controlled clean-speech head correction',
        noisy_development_recall_constraint='maximum 1 percentage point overall drop and 2 points per corpus from baseline' if robust else None,
        script_sha256=sha(Path(__file__)),
        note='legacy_mask is a controlled mask ablation, not a reproduction of original end-to-end augmentation')
    write_json(run/'protocol.json',spec)
    m=detector().cuda().eval()
    for p in m.parameters():p.requires_grad_(False)
    for name,p in m.head.named_parameters():p.requires_grad_(not name.startswith('out.'))
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4,weight_decay=.001)
    dev_records=[records[i] for i in dev]
    base_scores=score_head(m,records,feat,dev)
    base_metrics=metrics(dev_records,base_scores)
    if robust:
        base_noisy=metrics(dev_records,score_head(m,records,noisy_feat,dev))
    best_obj=float('inf'); best_step=None;history=[]
    pools={}
    for corpus in ['azure','livekit']:
        for cat in ['positive','adversarial','speech']:
            pools[corpus,cat]=[i for i in fit if records[i]['corpus']==corpus and records[i]['category']==cat]
    rng=np.random.default_rng(SEED)
    placement_rng=np.random.default_rng(SEED+1)
    augmentation_rng=np.random.default_rng(SEED+2)
    start=time.time()
    print('baseline dev',json.dumps(compact(base_metrics)),flush=True)
    if robust:print('baseline noisy dev',json.dumps(compact(base_noisy)),flush=True)
    for step in range(1,args.steps+1):
        selected=[];cats=[]
        for cat,n in [('positive',16),('adversarial',16),('speech',4)]:
            for corpus in ['azure','livekit']:
                ids=rng.choice(pools[corpus,cat],n,replace=True)
                selected.extend(ids);cats.extend([cat]*n)
        # Full-sequence head mining uses the same frozen encoder activations as streaming.
        # It supervises the actual high-scoring confuser frame, even when clip padding
        # would move that frame out of the official last-eight-frame loss interval.
        ws=[windows(records[i],noisy_feat if robust and augmentation_rng.random()<.5 else feat) for i in selected]
        x=torch.from_numpy(np.concatenate(ws)).cuda()
        with torch.no_grad():
            old=torch.cat([m.head(xx) for xx in x.split(512)])
        offset=0;chosen=[];labels=[];weights=[];empty=0
        for i,w,cat in zip(selected,ws,cats):
            r=records[i];n=len(w);t=np.arange(1,n+1)*.08
            if cat=='positive':
                mask=(t>=r['phrase_onset_s'])&(t<=r['phrase_offset_s']+.75)
            elif args.mode=='legacy_mask' and cat=='adversarial':
                u=placement_rng.uniform(-.3,1.2)
                mask=(t>=r['offset_s']+u-.56)&(t<=r['offset_s']+u)
            else:mask=np.ones(n,dtype=bool)
            idx=np.flatnonzero(mask)
            if not len(idx):
                empty+=1;offset+=n;continue
            eligible=torch.as_tensor(idx,device='cuda')+offset
            top=eligible[old[eligible].topk(min(3,len(idx))).indices]
            chosen.append(x[top]);labels.extend([float(cat=='positive')]*len(top))
            # per-clip and per-category normalization; synthetic source weights equal
            weight={'positive':.5/32,'adversarial':.4/32,'speech':.1/8}[cat]/len(top)
            weights.extend([weight]*len(top));offset+=n
        train_x=torch.cat(chosen)
        logits=(m.head(train_x)-CALIBRATION)/TEMPERATURE
        loss=(F.binary_cross_entropy_with_logits(logits,torch.tensor(labels,device='cuda'),reduction='none')*
              torch.tensor(weights,device='cuda')).sum()
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.))
        lr=1e-4*(.25+.75*.5*(1+math.cos(math.pi*step/args.steps)))
        for g in opt.param_groups:g['lr']=lr
        opt.step()
        if step%25==0: print('step',step,'loss',round(loss.item(),5),'grad',round(grad,4),'seconds',round(time.time()-start,1),flush=True)
        if step%100==0 or step==args.steps:
            scores=score_head(m,records,feat,dev); mm=metrics(dev_records,scores)
            eligible=mm['positive']['rate']>=base_metrics['positive']['rate']-.02 and all(
                mm[c+'|positive']['rate']>=base_metrics[c+'|positive']['rate']-.03 for c in ['azure','livekit'])
            obj=mm['adversarial']['rate']
            row=dict(step=step,loss=loss.item(),gradient_norm=grad,elapsed_s=time.time()-start,
                     metrics=compact(mm),eligible=eligible)
            if robust:
                nm=metrics(dev_records,score_head(m,records,noisy_feat,dev))
                eligible=eligible and nm['positive']['rate']>=base_noisy['positive']['rate']-.01 and all(
                    nm[c+'|positive']['rate']>=base_noisy[c+'|positive']['rate']-.02 for c in ['azure','livekit'])
                obj=(obj+nm['adversarial']['rate'])/2
                row.update(noisy_metrics=compact(nm),eligible=eligible)
            history.append(row);write_json(run/'history.json',history)
            print('dev',json.dumps(row),flush=True)
            if eligible and obj<best_obj:
                best_obj=obj;best_step=step
                torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},run/'best_uncalibrated.pt')
                result=dict(step=step,metrics=mm,baseline_metrics=base_metrics,protocol_sha256=sha(run/'protocol.json'))
                if robust:result.update(noisy_metrics=nm,baseline_noisy_metrics=base_noisy)
                write_json(run/'selected.json',result)
    torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},run/'last_uncalibrated.pt')
    write_json(run/'completion.json',dict(best_step=best_step,eligible=best_step is not None,seconds=time.time()-start))
    print('complete best step',best_step,flush=True)

if __name__=='__main__':main()

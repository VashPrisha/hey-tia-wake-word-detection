import re
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from .common import *

def phrase(r):
    return re.sub(r'[^a-z ]','', (r.get('phrase') or r.get('text') or '').lower()).strip()

def windows(r,f):
    a=f[r['feature_offset']:r['feature_offset']+r['feature_length']]
    return np.lib.stride_tricks.sliding_window_view(a,16,axis=0).transpose(0,2,1)

@torch.inference_mode()
def score_head(m,records,features,indices=None):
    indices=list(range(len(records))) if indices is None else list(indices)
    scores={}
    for start in range(0,len(indices),16):
        ids=indices[start:start+16]
        w=[windows(records[i],features) for i in ids]
        x=torch.from_numpy(np.concatenate(w)).cuda()
        logits=torch.cat([m.head(xx) for xx in x.split(512)])
        probs=torch.sigmoid((logits-CALIBRATION)/TEMPERATURE).cpu().numpy()
        offset=0
        for i,ww in zip(ids,w): scores[records[i]['id']]=probs[offset:offset+len(ww)]; offset+=len(ww)
    return scores

def max_score(r,s):
    if r['label']:
        t=np.arange(1,len(s)+1,dtype=np.float32)*.08
        mask=(t>=r['phrase_onset_s'])&(t<=r['phrase_offset_s']+1.0)
        return float(s[mask].max()) if mask.any() else 0.
    return float(s.max()) if len(s) else 0.

def metrics(records,scores):
    groups=defaultdict(list)
    for r in records:
        if r['id'] not in scores: continue
        s=max_score(r,scores[r['id']]); hit=s>=.5
        groups['positive' if r['label'] else 'negative'].append((hit,s,r['label']))
        groups[r['category']].append((hit,s,r['label'])) if r['category'] not in ['positive','negative'] else None
        groups[f"{r['corpus']}|{r['category']}"].append((hit,s,r['label']))
        if not r['label'] and r['category']=='adversarial': groups[f'phrase|{phrase(r)}'].append((hit,s,0))
    out={k:dict(n=len(v),hits=sum(x[0] for x in v),rate=float(np.mean([x[0] for x in v])),
               mean_score=float(np.mean([x[1] for x in v])),p50=float(np.median([x[1] for x in v]))) for k,v in groups.items()}
    allv=groups['positive']+groups['negative']
    out['auroc']=float(roc_auc_score([x[2] for x in allv],[x[1] for x in allv]))
    return out

def save_official(mname, records,scores,out):
    from livekit_wakeword_bench.bench import SampleResult, evaluate, BenchConfigRun
    results=[SampleResult(r['id'],np.arange(1,len(scores[r['id']])+1,dtype=np.float32)*.08,
                          scores[r['id']],0.,r['duration_s']) for r in records]
    ev=evaluate(results,records,mname,BenchConfigRun(threshold=.5,debounce_s=2.,max_latency_s=1.))
    ev.save(out)
    write_json(Path(out)/'phrase_metrics.json',metrics(records,scores))
    return ev

if __name__=='__main__':
    from .features import load_features
    runtime_setup()
    records,f=load_features('train')
    if not (OUT/'features/train_baseline_scores.npz').exists():
        scores=score_head(detector().cuda(),records,f)
        np.savez_compressed(OUT/'features/train_baseline_scores.npz',**scores)
        write_json(OUT/'train_baseline_metrics.json',metrics(records,scores))
    records,f=load_features('validation')
    scores=score_head(detector().cuda(),records,f)
    original=np.load(OLD_EVAL/'baseline_v1/combined/scores.npz')
    errors=[float(np.max(np.abs(scores[r['id']]-original[r['id']]))) for r in records]
    same=all((max_score(r,scores[r['id']])>=.5)==(max_score(r,original[r['id']])>=.5) for r in records)
    write_json(OUT/'feature_scoring_parity.json',dict(rows=len(records),max_score_error=max(errors),
        p99_score_error=float(np.quantile(errors,.99)),all_decisions_identical=same,
        original_id_set_equal=set(scores)==set(original.files)))
    save_official('baseline_cached_features',records,scores,OUT/'evaluation/baseline_features')
    print(json.dumps({'max_error':max(errors),'all_decisions_identical':same,'metrics':metrics(records,scores)},indent=2))

"""Cache full-stream baseline encoder activations. All splits remain immutable."""
import io
import time
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from .common import *

FEATURES=OUT/'features'

def iter_rows(split):
    for corpus in ['azure','livekit']:
        for path in sorted((ADAPTER/corpus/'data').glob(f'{split}-*.parquet')):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
                rows=batch.to_pylist()
                for r in rows: r['corpus']=corpus
                yield path, rows

def decode(row):
    x,sr=sf.read(io.BytesIO(row['audio']['bytes']),dtype='float32')
    assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
    return x

def load_features(split):
    records=pq.read_table(FEATURES/f'{split}.parquet').to_pylist()
    f=np.memmap(FEATURES/f'{split}.f32',mode='r',dtype=np.float32).reshape(-1,96)
    return records, f

def active_end(x):
    # Diagnostic energy endpoint only; never relabels a clip or drives repair labels.
    n=len(x)//160
    rms=np.sqrt(np.mean(x[:n*160].reshape(n,160)**2,axis=1))
    idx=np.flatnonzero(rms>max(1e-4,float(rms.max())*.03))
    return float((idx[-1]+1)*.01) if len(idx) else 0.

@torch.inference_mode()
def build(split):
    FEATURES.mkdir(exist_ok=True)
    target=FEATURES/f'{split}.parquet'
    if target.exists(): print('already complete',split,flush=True); return
    m=detector().cuda()
    meta=[]; offset=0; start=time.time(); last_path=None
    with (FEATURES/f'{split}.f32').open('wb') as fout:
        for path,rows in iter_rows(split):
            if path!=last_path:
                print(split,path.name,len(meta),round(time.time()-start,1),flush=True)
                last_path=path
            audio=[decode(r) for r in rows]
            lengths=[len(a)//1280 for a in audio]
            wav=np.zeros((len(rows),32000+max(lengths)*1280),np.float32)
            for i,(a,n) in enumerate(zip(audio,lengths)): wav[i,32000:32000+n*1280]=a[:n*1280]
            f=m.norm(m.encoder(torch.from_numpy(wav).cuda())).cpu().numpy()
            for i,(r,n,a) in enumerate(zip(rows,lengths,audio)):
                feature=f[i,10:25+n].copy()
                feature.tofile(fout)
                r={k:v for k,v in r.items() if k!='audio'}
                r.update(feature_offset=offset,feature_length=len(feature),n_frames=n,
                         energy_end_s=active_end(a),audio_sha256=hashlib.sha256(a.tobytes()).hexdigest())
                meta.append(r); offset+=len(feature)
    pq.write_table(pa.Table.from_pylist(meta),target)
    write_json(FEATURES/f'{split}.json',dict(rows=len(meta),frames=offset,
        encoder_checkpoint_sha256=sha(BASE/'checkpoints/standard_uncalibrated.pt'),
        dtype='float32',shape=[offset,96],warmup_samples=32000,first_frame=10,
        duration_s=time.time()-start,metadata_sha256=sha(target)))
    print('complete',split,len(meta),time.time()-start,flush=True)

if __name__=='__main__':
    runtime_setup()
    build('train')
    build('validation')

from pathlib import Path
import hashlib
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'derived/model_audit_repair_v3'
OUT.mkdir(parents=True, exist_ok=True)
BASE = ROOT / 'derived/mixed_model_v1'
CONS = ROOT / 'derived/mixed_model_v2_conservative'
ADAPTER = ROOT / 'derived/mixed_adapter_v2_conservative/datasets'
OLD_EVAL = ROOT / 'derived/mixed_eval_v2_conservative_comparison/models'
THRESHOLD = 0.5
CALIBRATION = 3.750000009536743
TEMPERATURE = 2.0
SEED = 1711

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, (np.generic,)): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x))
    path.write_text(json.dumps(data, indent=2, default=convert, allow_nan=False), encoding='utf-8')

def detector(key='baseline', calibrated=False):
    from livekit.wakeword_train.nn import Detector, Encoder
    from livekit.wakeword_train.encoders import load_pretrained
    from livekit.wakeword_train.export import calibrate
    if key == 'reference':
        m = load_pretrained('standard').bake('Hey Tia')
    else:
        path = {'baseline': BASE / 'checkpoints/standard_uncalibrated.pt',
                'conservative': CONS / 'checkpoints/standard_uncalibrated.pt'}.get(key, key)
        m = Detector(Encoder())
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    if calibrated:
        c = (json.loads((CONS / 'calibration.json').read_text())['logit_at_target']
             if key == 'conservative' else CALIBRATION)
        calibrate(m, c, TEMPERATURE)
    return m.eval()

def runtime_setup():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

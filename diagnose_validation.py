"""Validation-only diagnosis for CMPE401 Zero-DCE.
Run beside train.py and evaluate.py. Does not train or touch the test split.
Compares native inference against 256x256 inference followed by upsampling.
"""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import torch
from train import DCENet, MODES
from evaluate import read, predict, classic, metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'validation_diagnostics'

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable')
    device = torch.device('cuda:0')
    split = json.loads((ROOT / 'data/split.json').read_text(encoding='utf-8'))
    assert len(split['val']) == 85, 'Expected 85 validation pairs'
    OUT.mkdir(exist_ok=True)
    models = {}
    for name in MODES:
        path = ROOT / 'outputs' / name / 'last.pth'
        model = DCENet().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models[name] = model.eval()
    rows = []
    for i, pair in enumerate(split['val'], 1):
        x, ref = read(ROOT / pair['low']), read(ROOT / pair['high'])
        assert x.shape == ref.shape
        h, w = x.shape[:2]
        small = cv2.resize(x, (256, 256), interpolation=cv2.INTER_LINEAR)
        def record(name, mode, y):
            rows.append(dict(image_id=i, method=name, mode=mode,
                             input_brightness=float(x.mean()), reference_brightness=float(ref.mean()),
                             **metrics(y, ref)))
        for name in ('Original', 'Gamma', 'CLAHE'):
            record(name, 'native', classic(x, name))
        for name, model in models.items():
            record(name, 'native', predict(x, model, device))
            y = predict(small, model, device)
            y = np.clip(cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
            record(name, 'resize256_upsample', y)
        print(f'Validation image {i}/85', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'per_image.csv', index=False)
    cols = ['psnr', 'ssim', 'mae', 'brightness', 'input_brightness', 'reference_brightness', 'near_saturation_pct']
    summary = df.groupby(['method', 'mode'])[cols].mean().reset_index()
    summary.to_csv(OUT / 'summary.csv', index=False)
    print(summary.to_string(index=False))
    print('VALIDATION DIAGNOSTICS COMPLETE:', OUT, flush=True)

if __name__ == '__main__':
    main()

"""CMPE401 Zero-DCE: validation-only second-round exposure and inference study.
Place beside train.py and evaluate.py. No test set access or overwriting round-one files.
"""
from pathlib import Path
import argparse, csv, json, time
import numpy as np
import pandas as pd
import cv2
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from train import DCENet, LowImages, seed_all, losses, MODES
from evaluate import read, predict, classic, metrics, corrupt

ROOT = Path(__file__).resolve().parent
NEW = {'E_fixed040': 0.40, 'F_fixed045': 0.45, 'G_adaptive_v2': 'adaptive_v2'}
MODES_INFER = ('native', 'resize256_upsample', 'curve256_native')
CONDITIONS = ('clean', 'uneven', 'noise_0.05', 'dark_0.25')


def target_for(x, strategy):
    if strategy == 'adaptive_v2':
        # Nondecreasing target; the required lift shrinks with input intensity.
        # E = mu + 0.40*(1-mu), hence E >= mu and E in [0.4,1].
        mu = F.avg_pool2d(x.mean(1, keepdim=True), 16)
        return 0.40 + 0.60 * mu
    return strategy


def epoch(model, loader, device, strategy, optimizer=None):
    model.train(optimizer is not None)
    sums, n = {}, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x in loader:
            x = x.to(device)
            y, curves = model(x)
            values = losses(x, y, curves, target_for(x, strategy))
            if not torch.isfinite(values['total']):
                raise RuntimeError('Non-finite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                values['total'].backward()
                optimizer.step()
            for k,v in values.items():
                sums[k] = sums.get(k,0.) + v.detach().item()*len(x)
            n += len(x)
    return {k:v/n for k,v in sums.items()}


def train_new(split, out, device, smoke=False):
    seed_all(42)
    initial = DCENet().state_dict()
    for name, strategy in NEW.items():
        dest = out/'models'/name
        dest.mkdir(parents=True, exist_ok=True)
        seed_all(42)
        model = DCENet().to(device)
        model.load_state_dict(initial)
        opt = torch.optim.Adam(model.parameters(),lr=1e-4)
        tr = split['train'][:8] if smoke else split['train']
        va = split['val'][:4] if smoke else split['val']
        batch, epochs = (2,1) if smoke else (8,50)
        loader = DataLoader(LowImages(tr),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(42),num_workers=0)
        val = DataLoader(LowImages(va),batch_size=batch,shuffle=False,num_workers=0)
        config = dict(mode=name,exposure_target=strategy,adaptive_formula='E=0.40+0.60*local_input_mean' if isinstance(strategy,str) else None,epochs=epochs,batch_size=batch,size=256,lr=1e-4,seed=42,loss_weights=dict(exposure=10,spatial=1,color=5,smooth=200),checkpoint_selection='final epoch',smoke=smoke,torch=str(torch.__version__),device=str(device))
        (dest/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        for i in range(1,epochs+1):
            t = time.perf_counter()
            a = epoch(model,loader,device,strategy,opt)
            b = epoch(model,val,device,strategy)
            row = dict(epoch=i,**{'train_'+k:v for k,v in a.items()},**{'val_'+k:v for k,v in b.items()},seconds=time.perf_counter()-t)
            with (dest/'history.csv').open('a',newline='',encoding='utf-8') as fh:
                writer=csv.DictWriter(fh,fieldnames=list(row))
                if i==1: writer.writeheader()
                writer.writerow(row)
            torch.save(model.state_dict(),dest/'last.pth')
            print(f'{name} Epoch {i}/{epochs}: train={a["total"]:.6f}, val={b["total"]:.6f}',flush=True)


def predict_modes(x,model,device):
    h,w=x.shape[:2]
    small=cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR)
    t=torch.from_numpy(np.ascontiguousarray(small.transpose(2,0,1))).unsqueeze(0).to(device)
    original=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(0).to(device)
    with torch.inference_mode():
        ys, curves = model(t)
        # Only the curve map is resized, rather than the output image.
        up=F.interpolate(curves,size=(h,w),mode='bilinear',align_corners=False)
        y=original
        for alpha in up.chunk(8,dim=1): y=y+alpha*y*(1-y)
        ys=ys[0].permute(1,2,0).cpu().numpy()
        yc=y[0].permute(1,2,0).cpu().numpy()
    return {'native':predict(x,model,device),'resize256_upsample':np.clip(cv2.resize(ys,(w,h),interpolation=cv2.INTER_LINEAR),0,1),'curve256_native':np.clip(yc,0,1)}


def evaluate_val(split,out,device,smoke=False):
    models={}
    for name in (*MODES,*NEW):
        base=ROOT/'outputs'/name if name in MODES else out/'models'/name
        config=json.loads((base/'config.json').read_text(encoding='utf-8'))
        history=pd.read_csv(base/'history.csv')
        expected=1 if smoke and name in NEW else 50
        assert config['epochs']==expected and len(history)==expected and bool(config['smoke'])==(smoke and name in NEW),name
        m=DCENet().to(device)
        m.load_state_dict(torch.load(base/'last.pth',map_location=device,weights_only=True))
        models[name]=m.eval()
    rows=[]
    pairs=split['val'][:2] if smoke else split['val']
    for idx,pair in enumerate(pairs):
        x,ref=read(ROOT/pair['low']),read(ROOT/pair['high'])
        assert x.shape==ref.shape
        for condition in CONDITIONS if not smoke else ('clean',):
            z=corrupt(x,condition,idx+1000) # independent noise seeds vs first test experiment
            h,w=z.shape[:2]
            small=cv2.resize(z,(256,256),interpolation=cv2.INTER_LINEAR)
            def record(name,mode,y):
                rows.append(dict(image_id=idx+1,image_name=Path(pair['low']).name,condition=condition,method=name,mode=mode,input_brightness=float(z.mean()),reference_brightness=float(ref.mean()),**metrics(y,ref)))
            for name in ('Original','Gamma','CLAHE'):
                record(name,'native',classic(z,name))
                record(name,'resize256_upsample',np.clip(cv2.resize(classic(small,name),(w,h),interpolation=cv2.INTER_LINEAR),0,1))
            for name,model in models.items():
                for mode,y in predict_modes(z,model,device).items(): record(name,mode,y)
        print(f'Validation image {idx+1}/{len(pairs)}',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/'per_image_validation.csv',index=False)
    cols=['psnr','ssim','mae','brightness','input_brightness','reference_brightness','near_saturation_pct','reference_near_saturation_pct']
    summary=df.groupby(['condition','method','mode'])[cols].mean().reset_index()
    summary.to_csv(out/'validation_summary.csv',index=False)
    print(summary[summary.condition=='clean'][['method','mode','psnr','ssim','mae','brightness']].to_string(index=False))
    print('ROUND 2 VALIDATION COMPLETE:',out,flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--eval-only',action='store_true'); args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    device=torch.device('cuda:0')
    out=ROOT/('round2_smoke' if args.smoke else 'round2_results')
    split=json.loads((ROOT/'data/split.json').read_text(encoding='utf-8'))
    assert len(split['train'])==400 and len(split['val'])==85
    if not args.eval_only:
        out.mkdir(exist_ok=False) # protect earlier experiments
        (out/'protocol.json').write_text(json.dumps(dict(dataset='LOL-v1 training and validation only',new_models=NEW,conditions=CONDITIONS,inference_modes=MODES_INFER,selection='primary: clean validation native PSNR; secondary SSIM, MAE, stress metrics and visual quality; inference modes compared separately',prior_test='official test already examined; future comparisons on it exploratory',noise_seed='43000 + zero-based image index',training='same settings as round one; no normal-exposure targets in training'),indent=2),encoding='utf-8')
        train_new(split,out,device,args.smoke)
    evaluate_val(split,out,device,args.smoke)

if __name__=='__main__': main()

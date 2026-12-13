"""Frozen evaluation of CMPE401 Zero-DCE models; no training or parameter tuning.
Run beside train.py, evaluate.py and round2_experiment.py.
Default: previously examined LOL-v1 official test (exploratory).
Optional: --external PATH, with PATH/low and PATH/high holding paired images
with matching filenames (or stems); use a genuinely unseen paired dataset.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import pandas as pd
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import DCENet, MODES
from evaluate import read, classic, metrics, corrupt, CONDITIONS
from round2_experiment import NEW, predict_modes, MODES_INFER
ROOT=Path(__file__).resolve().parent
METHODS=['Original','Gamma','CLAHE',*MODES,*NEW]

def external_pairs(root):
    def index(folder):
        if not folder.is_dir(): raise ValueError(f'Missing {folder}')
        files=[p for p in folder.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}]
        result={p.stem:p for p in files}
        if len(result)!=len(files): raise ValueError('Duplicate image stems')
        return result
    low,high=index(root/'low'),index(root/'high')
    if not low or low.keys()!=high.keys(): raise ValueError('Low/high image stems must match exactly')
    return [dict(low=low[k],high=high[k]) for k in sorted(low)]

def load_models(device):
    models={}
    for name in (*MODES,*NEW):
        path=ROOT/'outputs'/name if name in MODES else ROOT/'round2_results/models'/name
        cfg=json.loads((path/'config.json').read_text(encoding='utf-8'))
        h=pd.read_csv(path/'history.csv')
        if cfg['epochs']!=50 or list(h.epoch)!=list(range(1,51)) or cfg['smoke']:
            raise ValueError(f'Not a completed official 50-epoch run: {name}')
        m=DCENet().to(device); m.load_state_dict(torch.load(path/'last.pth',map_location=device,weights_only=True)); models[name]=m.eval()
    return models

def plot_panel(panel,path):
    fig,axes=plt.subplots(2,5,figsize=(17,7))
    for ax,(name,img) in zip(axes.flat,panel):
        ax.imshow(np.clip(img,0,1)); ax.set_title(name,fontsize=10); ax.axis('off')
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--external',type=Path); ap.add_argument('--cpu',action='store_true'); args=ap.parse_args()
    if not args.cpu and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    device=torch.device('cpu' if args.cpu else 'cuda:0')
    if args.external:
        pairs=external_pairs(args.external.resolve()); out=ROOT/'external_evaluation'; dataset='User-supplied paired external dataset; independence must be documented'
    else:
        split=json.loads((ROOT/'data/split.json').read_text(encoding='utf-8')); pairs=split['test']; assert len(pairs)==15
        out=ROOT/'final_evaluation'; dataset='LOL-v1 official 15-pair test, previously examined; exploratory, not independent confirmation'
    models=load_models(device)
    if out.exists(): raise FileExistsError(f'{out} already exists; rename it before rerunning')
    out.mkdir(); (out/'examples').mkdir(); rows=[]
    config=dict(dataset=dataset,n_pairs=len(pairs),checkpoint='epoch 50 for all 7 models',device=str(device),torch=str(torch.__version__),conditions=CONDITIONS,primary='native PSNR; G selected on validation before this evaluation',secondary='SSIM, MAE, stress results; all inference modes retained',noise_seed='42000 + zero-based index; original test protocol',gamma=.5,clahe_clip=2,clahe_grid=[8,8],near_saturation='mean RGB >= 0.98')
    (out/'protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for i,p in enumerate(pairs):
        x,ref=read(ROOT/p['low']),read(ROOT/p['high']); assert x.shape==ref.shape,(p,x.shape,ref.shape)
        h,w=x.shape[:2]
        for condition in CONDITIONS:
            z=corrupt(x,condition,i); small=cv2.resize(z,(256,256),interpolation=cv2.INTER_LINEAR); results={}
            def record(name,mode,y):
                results[name,mode]=y
                rows.append(dict(image_id=i+1,image_name=Path(p['low']).name,condition=condition,method=name,mode=mode,**metrics(y,ref)))
            for name in METHODS:
                if name in models:
                    for mode,y in predict_modes(z,models[name],device).items(): record(name,mode,y)
                else:
                    record(name,'native',classic(z,name))
                    record(name,'resize256_upsample',np.clip(cv2.resize(classic(small,name),(w,h),interpolation=cv2.INTER_LINEAR),0,1))
            if i in (0,4,9) and condition in ('clean','dark_0.25','uneven','noise_0.05'):
                panel=[('Input',z),('Reference',ref)]+[(name,results[name,'native']) for name in ['Gamma','CLAHE','A_baseline','B_low','D_adaptive','E_fixed040','F_fixed045','G_adaptive_v2']]
                plot_panel(panel,out/'examples'/f'{i+1:03d}_{condition}_native.png')
                panel=[('Input',z),('Reference',ref)]+[(f'{name}\n{mode}',results[name,mode]) for name in ['Gamma','CLAHE','A_baseline','B_low','D_adaptive','E_fixed040','F_fixed045','G_adaptive_v2'] for mode in ['resize256_upsample']]
                plot_panel(panel,out/'examples'/f'{i+1:03d}_{condition}_resize.png')
                panel=[('Input',z),('Reference',ref)]+[(f'G: {mode}',results['G_adaptive_v2',mode]) for mode in MODES_INFER]+[(f'A: {mode}',results['A_baseline',mode]) for mode in MODES_INFER]
                plot_panel(panel,out/'examples'/f'{i+1:03d}_{condition}_inference.png')
        print(f'Image {i+1}/{len(pairs)}',flush=True)
    df=pd.DataFrame(rows); assert len(df)==len(pairs)*len(CONDITIONS)*27
    df.to_csv(out/'per_image_metrics.csv',index=False)
    cols=['psnr','ssim','mae','brightness','near_saturation_pct','reference_near_saturation_pct']; summary=df.groupby(['condition','method','mode'])[cols].mean().reset_index(); summary.to_csv(out/'summary.csv',index=False)
    for metric in ('psnr','ssim','mae'):
        clean=summary[summary.condition=='clean'].pivot(index='method',columns='mode',values=metric).reindex(METHODS)
        ax=clean.plot.bar(figsize=(12,5)); ax.set_ylabel(metric.upper()); ax.set_title('Frozen evaluation: clean low-light inputs'); ax.legend(fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(out/f'clean_{metric}.png',dpi=180); plt.close(ax.figure)
    x=read(ROOT/pairs[0]['low']); times=[]
    for name in METHODS[1:]:
        for mode in (MODES_INFER if name in models else ('native','resize256_upsample')):
            # Full pipeline for original-size image; includes transfer and preprocessing.
            def run():
                if name in models:
                    # Separate operations for each mode, so timings never include other modes.
                    from evaluate import predict
                    if mode=='native': return predict(x,models[name],device)
                    h,w=x.shape[:2]; small=cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR)
                    if mode=='resize256_upsample': return cv2.resize(predict(small,models[name],device),(w,h),interpolation=cv2.INTER_LINEAR)
                    from torch.nn import functional as F
                    t=torch.from_numpy(np.ascontiguousarray(small.transpose(2,0,1))).unsqueeze(0).to(device)
                    y=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(0).to(device)
                    with torch.inference_mode():
                        _,c=models[name](t); c=F.interpolate(c,size=(h,w),mode='bilinear',align_corners=False)
                        for a in c.chunk(8,dim=1): y=y+a*y*(1-y)
                        return y[0].permute(1,2,0).cpu().numpy()
                if mode=='native': return classic(x,name)
                return cv2.resize(classic(cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR),name),(x.shape[1],x.shape[0]),interpolation=cv2.INTER_LINEAR)
            for _ in range(3): run()
            samples=[]
            for _ in range(10):
                if name in models and device.type=='cuda': torch.cuda.synchronize()
                t=time.perf_counter(); run()
                if name in models and device.type=='cuda': torch.cuda.synchronize()
                samples.append((time.perf_counter()-t)*1000)
            times.append(dict(method=name,mode=mode,median_ms=np.median(samples),parameters=sum(p.numel() for p in models[name].parameters()) if name in models else 0,device=str(device) if name in models else 'cpu',height=x.shape[0],width=x.shape[1]))
    pd.DataFrame(times).to_csv(out/'timing.csv',index=False)
    print(summary[(summary.condition=='clean')&(summary['mode']=='native')][['method','psnr','ssim','mae']].to_string(index=False)); print('FINAL EVALUATION COMPLETE:',out,flush=True)
if __name__=='__main__': main()

"""CMPE401: fixed-checkpoint Zero-DCE evaluation. Run beside train.py.
No training, no test-set tuning. All output is written to evaluation_results/.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import DCENet, MODES

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evaluation_results'
METHODS=['Original','Gamma','CLAHE',*MODES]
CONDITIONS=['clean','dark_0.5','dark_0.25','uneven','noise_0.02','noise_0.05','noise_0.10']

def read(path):
    with Image.open(path) as im: return np.asarray(im.convert('RGB'),dtype=np.float32)/255

def corrupt(x,condition,idx):
    if condition=='clean': return x.copy()
    if condition.startswith('dark_'): return x*float(condition.split('_')[1])
    if condition=='uneven':
        # Fixed horizontal illumination gradient, 25% to 100% of observed low-light input.
        return x*np.linspace(.25,1,x.shape[1],dtype=np.float32)[None,:,None]
    if condition.startswith('noise_'):
        # Same realization for every method, different realization per image; same underlying noise across severities.
        noise=np.random.default_rng(42000+idx).standard_normal(x.shape).astype(np.float32)
        return np.clip(x+float(condition.split('_')[1])*noise,0,1)
    raise ValueError(condition)

def classic(x,method):
    if method=='Original': return x.copy()
    if method=='Gamma': return np.sqrt(x) # gamma 0.5, fixed before testing
    if method=='CLAHE':
        rgb=np.rint(x*255).astype(np.uint8)
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
        lab[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(lab[:,:,0])
        return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB).astype(np.float32)/255
    raise ValueError(method)

def predict(x,model,device):
    t=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(0).to(device)
    with torch.inference_mode(): y,_=model(t)
    return np.clip(y[0].permute(1,2,0).cpu().numpy(),0,1)

def metrics(y,ref):
    err=y-ref
    # Near saturation is defined by RGB mean, not a direct measurement of clipping.
    sat=100*np.mean(y.mean(axis=2)>=.98)
    return dict(psnr=peak_signal_noise_ratio(ref,y,data_range=1.),ssim=structural_similarity(ref,y,channel_axis=-1,data_range=1.),mae=np.mean(np.abs(err)),brightness=np.mean(y),near_saturation_pct=sat,reference_near_saturation_pct=100*np.mean(ref.mean(axis=2)>=.98))

def timing(x,method,model,device):
    f=(lambda:predict(x,model,device)) if model is not None else (lambda:classic(x,method))
    for _ in range(3): f()
    times=[]
    for _ in range(10):
        if model is not None and device.type=='cuda': torch.cuda.synchronize()
        t=time.perf_counter(); f()
        if model is not None and device.type=='cuda': torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
    return np.median(times)

def plots(summary):
    for metric in ['psnr','ssim','mae','near_saturation_pct']:
        fig,ax=plt.subplots(figsize=(10,5)); clean=summary[summary.condition=='clean'].set_index('method').reindex(METHODS)
        ax.bar(clean.index,clean[metric]);ax.set_ylabel(metric);ax.set_title('LOL-v1: original low-light test inputs');ax.tick_params(axis='x',rotation=28);fig.tight_layout();fig.savefig(OUT/f'{metric}_clean.png',dpi=200);plt.close(fig)
    for metric in ['psnr','ssim']:
        for conditions,tag in [(CONDITIONS[:3],'darkness'),(['clean',*CONDITIONS[-3:]],'noise')]:
            fig,ax=plt.subplots(figsize=(9,5))
            for m in METHODS:
                s=summary[summary.method==m].set_index('condition').reindex(conditions);ax.plot(conditions,s[metric],marker='o',label=m)
            ax.set_ylabel(metric);ax.legend(fontsize=8,ncol=2);ax.set_title(f'{tag.title()} stress test');fig.tight_layout();fig.savefig(OUT/f'{tag}_{metric}.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,name in zip(axes.flat,MODES):
        d=pd.read_csv(ROOT/'outputs'/name/'history.csv');ax.plot(d.epoch,d.train_total,label='Training');ax.plot(d.epoch,d.val_total,label='Validation');ax.set_title(name);ax.set_xlabel('Epoch');ax.set_ylabel('Total loss');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=200);plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cpu',action='store_true');args=ap.parse_args()
    if not args.cpu and not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    device=torch.device('cpu' if args.cpu else 'cuda:0')
    split=json.loads((ROOT/'data/split.json').read_text(encoding='utf-8'))
    assert len(split['test'])==15, 'Expected 15 official test pairs'
    models={}
    for name in MODES:
        config=json.loads((ROOT/'outputs'/name/'config.json').read_text(encoding='utf-8'))
        hist=pd.read_csv(ROOT/'outputs'/name/'history.csv')
        assert config['epochs']==50 and len(hist)==50 and not config['smoke'],f'Unexpected training run: {name}'
        model=DCENet().to(device);model.load_state_dict(torch.load(ROOT/'outputs'/name/'last.pth',map_location=device,weights_only=True));model.eval();models[name]=model
    OUT.mkdir(exist_ok=True); (OUT/'examples').mkdir(exist_ok=True)
    rows=[]; times=[]
    print('Device:',device,flush=True)
    for idx,pair in enumerate(split['test']):
        x,ref=read(ROOT/pair['low']),read(ROOT/pair['high']); assert x.shape==ref.shape
        print(f'Test image {idx+1}/15',flush=True)
        for condition in CONDITIONS:
            z=corrupt(x,condition,idx); panel=[z]; titles=['Input']
            for method in METHODS:
                y=predict(z,models[method],device) if method in models else classic(z,method)
                rows.append(dict(image_id=idx+1,image_name=Path(pair['low']).name,condition=condition,method=method,**metrics(y,ref)))
                if method!='Original':panel.append(y);titles.append(method)
            if idx in (0,4,9) and condition in ('clean','dark_0.25','uneven','noise_0.05'):
                panel.append(ref);titles.append('Reference');fig,axes=plt.subplots(2,4,figsize=(13,7))
                for ax,im,title in zip(axes.flat,panel,titles):ax.imshow(im);ax.set_title(title);ax.axis('off')
                fig.tight_layout();fig.savefig(OUT/'examples'/f'{idx+1:02d}_{condition}.png',dpi=150);plt.close(fig)
        if idx==0:
            # Same 256x256 RGB image and batch size 1. Includes CPU/GPU transfer and conversion.
            small=cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR)
            for method in METHODS[1:]:
                times.append(dict(method=method,median_ms=timing(small,method,models.get(method),device),parameters=sum(p.numel() for p in models[method].parameters()) if method in models else 0,device=str(device) if method in models else 'cpu'))
    df=pd.DataFrame(rows);df.to_csv(OUT/'per_image_metrics.csv',index=False)
    cols=['psnr','ssim','mae','brightness','near_saturation_pct','reference_near_saturation_pct'];summary=df.groupby(['method','condition'],sort=False)[cols].mean().reset_index();summary.to_csv(OUT/'benchmark_summary.csv',index=False)
    pd.DataFrame(times).to_csv(OUT/'inference_timing.csv',index=False)
    (OUT/'evaluation_config.json').write_text(json.dumps(dict(checkpoint='epoch 50',dataset='LOL-v1 official 15-pair test',image_size='native for quality; 256x256 for timing',gamma=.5,clahe_clip=2,clahe_grid=[8,8],conditions=CONDITIONS,noise_seed='42000 + zero-based image index',near_saturation='mean RGB >= 0.98',timing='median 10 runs after 3 warmups; includes transfers; one image; CPU traditional methods',device=str(device),torch=str(torch.__version__)),indent=2),encoding='utf-8')
    plots(summary)
    print(summary[summary.condition=='clean'][['method','psnr','ssim','mae']].to_string(index=False));print('EVALUATION COMPLETE:',OUT,flush=True)

if __name__=='__main__': main()

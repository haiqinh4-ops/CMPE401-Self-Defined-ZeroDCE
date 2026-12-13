"""PyTorch methodological reproduction of Zero-DCE; independent exposure study."""
from pathlib import Path
import argparse, csv, json, random, time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ROOT=Path(__file__).resolve().parent
MODES={'A_baseline':0.6,'B_low':0.5,'C_high':0.7,'D_adaptive':None}

class DCENet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList(nn.Conv2d(i,o,3,padding=1) for i,o in [(3,32),(32,32),(32,32),(32,32),(64,32),(64,32),(64,24)])
    def forward(self,x):
        a,b,c,d,e,f,g=self.layers
        x1=F.relu(a(x)); x2=F.relu(b(x1)); x3=F.relu(c(x2)); x4=F.relu(d(x3))
        x5=F.relu(e(torch.cat((x3,x4),1))); x6=F.relu(f(torch.cat((x2,x5),1)))
        curves=torch.tanh(g(torch.cat((x1,x6),1)))
        y=x
        for alpha in curves.chunk(8,dim=1): y=y+alpha*y*(1-y)
        return y,curves

def losses(x,y,curves,target):
    # Keras-inspired squared exposure error. The paper uses absolute error.
    x16=F.avg_pool2d(x.mean(1,keepdim=True),16)
    y16=F.avg_pool2d(y.mean(1,keepdim=True),16)
    e=(0.7-0.3*x16).clamp(0.5,0.7) if target is None else target
    exposure=(y16-e).square().mean()
    x4=F.avg_pool2d(x.mean(1,keepdim=True),4)
    y4=F.avg_pool2d(y.mean(1,keepdim=True),4)
    delta=x4-y4
    kernel=delta.new_tensor([[[[0,0,0],[-1,1,0],[0,0,0]]],[[[0,0,0],[0,1,-1],[0,0,0]]],[[[0,-1,0],[0,1,0],[0,0,0]]],[[[0,0,0],[0,1,0],[0,-1,0]]]])
    spatial=F.conv2d(delta,kernel,padding=1).square().sum(1).mean()
    r,g,b=y.mean((2,3)).unbind(1)
    color=((r-g).pow(4)+(r-b).pow(4)+(g-b).pow(4)+1e-12).sqrt().mean()
    smooth=2*((curves[:,:,1:,:]-curves[:,:,:-1,:]).square().mean()+(curves[:,:,:,1:]-curves[:,:,:,:-1]).square().mean())
    total=10*exposure+spatial+5*color+200*smooth
    return {'total':total,'exposure':exposure,'spatial':spatial,'color':color,'smooth':smooth}

class LowImages(Dataset):
    def __init__(self,rows,size=256): self.rows=rows; self.size=size
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        with Image.open(ROOT/self.rows[i]['low']) as im:
            a=np.asarray(im.convert('RGB').resize((self.size,self.size),Image.Resampling.BILINEAR),dtype=np.float32)/255
        return torch.from_numpy(a).permute(2,0,1).contiguous()

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def one_epoch(model,loader,device,target,opt=None):
    model.train(opt is not None); sums={}; count=0
    with torch.set_grad_enabled(opt is not None):
        for x in tqdm(loader,leave=False,desc='train' if opt else 'val'):
            x=x.to(device); y,c=model(x); vals=losses(x,y,c,target)
            if not torch.isfinite(vals['total']): raise RuntimeError('Non-finite loss')
            if opt is not None:
                opt.zero_grad(set_to_none=True); vals['total'].backward(); opt.step()
            for k,v in vals.items(): sums[k]=sums.get(k,0)+v.detach().item()*len(x)
            count+=len(x)
    return {k:v/count for k,v in sums.items()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--epochs',type=int,default=50); ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--model',choices=['all',*MODES],default='all'); ap.add_argument('--cpu',action='store_true'); args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1: ap.error('positive epochs and batch size required')
    if not args.cpu and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; do not start official training on CPU')
    device=torch.device('cpu' if args.cpu else 'cuda:0')
    print('Device:',device,torch.cuda.get_device_name(0) if device.type=='cuda' else '',flush=True)
    split=json.loads((ROOT/'data/split.json').read_text(encoding='utf-8'))
    seed_all(); initial=DCENet().state_dict()
    print('Trainable parameters:',sum(p.numel() for p in DCENet().parameters()),flush=True)
    modes=['A_baseline'] if args.smoke else list(MODES) if args.model=='all' else [args.model]
    out=ROOT/('smoke_outputs' if args.smoke else 'outputs'); out.mkdir(exist_ok=True)
    for name in modes:
        dest=out/name; dest.mkdir(exist_ok=True)
        if (dest/'history.csv').exists(): raise RuntimeError(f'{dest} already has results; rename or back up folder before rerunning')
        seed_all(); model=DCENet().to(device); model.load_state_dict(initial)
        opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        tr=split['train'][:16] if args.smoke else split['train']; va=split['val'][:8] if args.smoke else split['val']
        batch=min(args.batch_size,2) if args.smoke else args.batch_size
        epochs=1 if args.smoke else args.epochs
        loader=DataLoader(LowImages(tr),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(42),num_workers=0)
        val=DataLoader(LowImages(va),batch_size=batch,shuffle=False,num_workers=0)
        config={'mode':name,'exposure_target':MODES[name],'adaptive_formula':'clip(0.7-0.3*local_input_mean,0.5,0.7)' if MODES[name] is None else None,'epochs':epochs,'batch_size':batch,'size':256,'lr':1e-4,'seed':42,'loss_weights':{'exposure':10,'spatial':1,'color':5,'smooth':200},'torch':str(torch.__version__),'device':str(device),'smoke':args.smoke,'checkpoint_selection':'final epoch'}
        (dest/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        for epoch in range(1,epochs+1):
            start=time.perf_counter(); t=one_epoch(model,loader,device,MODES[name],opt); v=one_epoch(model,val,device,MODES[name]); elapsed=time.perf_counter()-start
            row={'epoch':epoch,**{'train_'+k:x for k,x in t.items()},**{'val_'+k:x for k,x in v.items()},'seconds':elapsed}
            with (dest/'history.csv').open('a',newline='',encoding='utf-8') as fh:
                writer=csv.DictWriter(fh,fieldnames=list(row));
                if epoch==1: writer.writeheader()
                writer.writerow(row)
            torch.save(model.state_dict(),dest/'last.pth')
            print(f'{name} Epoch {epoch}/{epochs}: train_loss={t["total"]:.6f}, val_loss={v["total"]:.6f}, seconds={elapsed:.1f}',flush=True)
    print('SMOKE TEST PASSED' if args.smoke else 'TRAINING COMPLETE',flush=True)

if __name__=='__main__': main()

"""Download and verify LOL-v1. Never use test images for training."""
from pathlib import Path
import json, random, shutil, zipfile, urllib.request
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
URL = 'https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip'
EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}

def pairs(low):
    high = low.parent / 'high'
    if not high.is_dir():
        raise RuntimeError(f'Missing paired high directory: {high}')
    def index(folder):
        result = {}
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in EXTS:
                if p.stem in result: raise RuntimeError(f'Duplicate image stem: {p}')
                result[p.stem] = p
        return result
    a, b = index(low), index(high)
    if a.keys() != b.keys(): raise RuntimeError(f'Unmatched pairs in {low}')
    records = []
    for key in sorted(a):
        with Image.open(a[key]) as im, Image.open(b[key]) as ref:
            if im.size != ref.size: raise RuntimeError(f'Mismatched pair size: {key}')
            im.verify(); ref.verify()
        records.append({'low': a[key].relative_to(ROOT).as_posix(), 'high': b[key].relative_to(ROOT).as_posix()})
    return records

def main():
    DATA.mkdir(exist_ok=True)
    candidates = [p for p in DATA.rglob('low') if p.is_dir() and (p.parent/'high').is_dir()]
    if not candidates:
        archive = DATA/'lol_dataset.zip'
        if not archive.exists():
            tmp = archive.with_suffix('.part')
            print('Downloading LOL-v1 ...', flush=True)
            try:
                with urllib.request.urlopen(URL, timeout=90) as src, tmp.open('wb') as dst:
                    total = int(src.headers.get('Content-Length',0)); n=0
                    while True:
                        block = src.read(1024*1024)
                        if not block: break
                        dst.write(block); n+=len(block)
                        if n//(16*1024*1024) != (n-len(block))//(16*1024*1024):
                            print(f'Downloaded {n/1024**2:.0f} MB' + (f' / {total/1024**2:.0f} MB' if total else ''), flush=True)
                tmp.replace(archive)
            except Exception:
                print(f'If download fails, manually download {URL} and save as {archive}')
                raise
        print('Extracting ...', flush=True)
        with zipfile.ZipFile(archive) as z:
            target = DATA.resolve()
            for item in z.infolist():
                if not (DATA/item.filename).resolve().is_relative_to(target): raise RuntimeError('Unsafe archive path')
            z.extractall(DATA)
        candidates = [p for p in DATA.rglob('low') if p.is_dir() and (p.parent/'high').is_dir()]
    groups = [(p,pairs(p)) for p in candidates]
    train = [(p,r) for p,r in groups if len(r)==485]
    test = [(p,r) for p,r in groups if len(r)==15]
    if len(train)!=1 or len(test)!=1:
        raise RuntimeError(f'Expected exactly one 485-pair and one 15-pair set; found {[(str(p),len(r)) for p,r in groups]}')
    pool = train[0][1]; random.Random(42).shuffle(pool)
    split = {'seed':42,'train':pool[:400],'val':pool[400:],'test':test[0][1]}
    (DATA/'split.json').write_text(json.dumps(split,indent=2),encoding='utf-8')
    for k in ('train','val','test'): print(f'{k}: {len(split[k])} pairs')
    print('DATA CHECK PASSED', flush=True)

if __name__=='__main__': main()

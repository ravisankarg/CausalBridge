"""Read-only dependency checks for the primary study. No downloads."""
from pathlib import Path
import argparse, hashlib, importlib.metadata as md, sys

HUB=Path.home()/'.cache/huggingface/hub'
ST='nreimers--mMiniLMv2-L12-H384-distilled-from-XLMR-Large'
TE='google--gemma-3-270m'
CFG='d828558d1a570cbbb5e62a8dbf85c8f18bf7982a'
WEIGHTS='7bb5245b14376eb5297d03d213f176ca0c4a6b04'
GEMMA='9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1'
def inputs():
    for model,revision,files in [(ST,CFG,['config.json','tokenizer.json']),
                             (ST,WEIGHTS,['model.safetensors']),
                             (TE,GEMMA,['config.json','tokenizer.json','model.safetensors'])]:
        for file in files:
            path=HUB/('models--'+model)/'snapshots'/revision/file
            yield path,None
    yield Path('../CGQP/data/corpus-v4/prepared/train.jsonl'),'cec2d00e8d728ac3f0b3e90b74653f3825d91f341441019891a39644fff2be8f'
    yield Path.home()/'.cache/cgqp-benchmarks/amazon-massive-dataset-1.1.tar.gz','4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<21),b''):h.update(b)
    return h.hexdigest()
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--hash-corpus',action='store_true')
    cli.add_argument('--cuda',action='store_true')
    args=cli.parse_args()
    problems=[]
    for line in Path('requirements.txt').read_text().splitlines():
        if '==' not in line:continue
        name,pin=line.split('==')
        try:version=md.version(name)
        except md.PackageNotFoundError:version='missing'
        if version!=pin:problems.append(f'{name} {version} expected {pin}')
    for path,expected in inputs():
        if not path.is_file():
            problems.append(f'Missing {path}')
            continue
        if path.name=='train.jsonl':
            if path.stat().st_size!=38752736027:problems.append('Train file length mismatch')
            if not args.hash_corpus:continue
        if path.name=='model.safetensors':expected=path.resolve().name
        if expected and sha(path)!=expected:problems.append(f'Checksum mismatch {path}')
    if args.cuda:
        import torch as t
        if not t.cuda.is_available() or not t.cuda.is_bf16_supported():problems.append('Need local BF16 NVIDIA GPU')
        else:print(t.cuda.get_device_name(0),t.ones(1,device='cuda:0'))
    if problems:raise SystemExit('\n'.join(problems))
    print('Input and package checks passed. Corpus SHA checked:',args.hash_corpus,'CUDA checked:',args.cuda)
if __name__=='__main__':main()

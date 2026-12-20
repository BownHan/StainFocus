"""Obtain the official encoder and verify the publisher's S3 multipart ETag."""
from pathlib import Path
import hashlib, subprocess, concurrent.futures
url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
dest=Path(__file__).resolve().parents[2]/'05_runs/segmentation_v042'
size=346378731
block=8388608
def part(i):
    start=i*block
    end=min(size,start+block)-1
    f=dest/f'piece_{i}'
    if not f.exists() or f.stat().st_size!=end-start+1:
        subprocess.run(['curl','--retry','3','--max-time','90','-fsSL','-r',f'{start}-{end}',url,'-o',str(f)],check=True)
    assert f.stat().st_size==end-start+1
    print(i,flush=True)
    return f
def main():
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        parts=list(pool.map(part,range(42)))
    assert hashlib.md5(b''.join(hashlib.md5(p.read_bytes()).digest() for p in parts)).hexdigest()=='f1eac11803a0452f9cb34a7a98c4c002'
    with (dest/'verified.pth').open('wb') as stream:
        for p in parts:stream.write(p.read_bytes())
    for p in parts:p.unlink()
if __name__=='__main__':main()

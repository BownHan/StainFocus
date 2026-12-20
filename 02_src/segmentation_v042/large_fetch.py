"""Obtain the official encoder and verify the publisher's S3 multipart ETag."""
from pathlib import Path
import hashlib, subprocess, concurrent.futures
url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
dest=Path(__file__).resolve().parents[2]/'05_runs/segmentation_v042'
size=1217586395
block=8388608
def part(i):
    start=i*block
    end=min(size,start+block)-1
    f=dest/f'largepiece_{i}'
    if not f.exists() or f.stat().st_size!=end-start+1:
        subprocess.run(['curl','--retry','3','--max-time','90','-fsSL','-r',f'{start}-{end}',url,'-o',str(f)],check=True)
    assert f.stat().st_size==end-start+1
    print(i,flush=True)
    return f
def main():
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        parts=list(pool.map(part,range(146)))
    assert hashlib.md5(b''.join(hashlib.md5(p.read_bytes()).digest() for p in parts)).hexdigest()=='cc03629d9da78b4829d02245498340b1'
    with (dest/'large.pth').open('wb') as stream:
        for p in parts:stream.write(p.read_bytes())
    for p in parts:p.unlink()
if __name__=='__main__':main()


"""Download the immutable public model without loading CUDA; verify weight hashes."""
import json,os,subprocess,traceback
from pathlib import Path
from common import sha,save
SRC=Path(__file__).resolve().parent;WORK=(Path(__file__).resolve().parents[2]/'09_foundation_reference')
P=json.loads((SRC/'protocol.json').read_text())
def main():
    os.nice(15);out=WORK/'model';out.mkdir(parents=True,exist_ok=True)
    files=json.loads((SRC/'model_files.json').read_text())
    files.sort(key=lambda x:(x['path'].endswith('.safetensors'),x['path']))
    receipts={}
    for x in files:
        n=x['path']
        if x.get('type')!='file' or n=='.gitattributes':continue
        assert '/' not in n
        path=out/n;expected=x.get('lfs',{}).get('oid')
        save(WORK/'DOWNLOAD_STATUS.json',{'file':n,'completed_files':len(receipts),'total_files':len(files)-1})
        if not path.exists():
            part=path.with_suffix(path.suffix+'.part')
            url=f"https://hf-mirror.com/{P['model_id']}/resolve/{P['revision']}/{n}"
            subprocess.run(['curl','--fail','--location','--retry','5','--retry-delay','10',
                '--connect-timeout','30','--speed-limit','1024','--speed-time','120',
                '--limit-rate','12M','--continue-at','-','--output',str(part),url],check=True)
            assert part.stat().st_size==x['size'],f'Size mismatch {n}'
            if expected:assert sha(part)==expected,f'Weight checksum mismatch {n}'
            part.replace(path)
        assert path.stat().st_size==x['size']
        digest=sha(path)
        if expected:assert digest==expected
        receipts[n]=digest
    from transformers import AutoProcessor,AutoConfig
    processor=AutoProcessor.from_pretrained(out,local_files_only=True)
    config=AutoConfig.from_pretrained(out,local_files_only=True)
    for letter in ['A','B']:assert len(processor.tokenizer.encode(letter,add_special_tokens=False))==1
    save(WORK/'MODEL_READY.json',{'revision':P['revision'],'files':receipts,'config_type':config.model_type})
if __name__=='__main__':
    try:main()
    except Exception as e:save(WORK/'PREPARATION_FAILED.json',{'error':str(e),'traceback':traceback.format_exc()});raise

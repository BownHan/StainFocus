from refine import *
import gc,fcntl
def execute(large=False):
    key='large' if large else 'head'
    guard=open(OUT/f'{key}4.lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    setup(2026)
    bank=[read_maps(i,large).cuda() for i in range(4)]
    for seed in (2026,2027,2028):
        for fold in range(5):
            root=OUT/f'{key}4_s{seed}_f{fold}'
            if (root/'ready.json').exists():
                receipt=json.loads((root/'ready.json').read_text())
                assert digest(root/'best.pt')==receipt['digest']
                continue
            fit(fold,seed,4,18,bank,large)
            gc.collect()
    print('Done, all 15 validation fits',flush=True)
if __name__=='__main__':execute('--large' in sys.argv)

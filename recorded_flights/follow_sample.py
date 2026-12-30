"""Separate fixed-camera follow-up on CTU test flights outside original test lists.
Images listed as training by MAV6D are never used to fit this study's model here.
Use only the four model/session groups with pre-existing background images.
"""
from select_images import *
from verify_alignment import check
def pick():
    with tarfile.open(CTU/'internal/data_and_runs.tar.gz') as f:
        for air in ['phantom4','mavic2']:
            def read(p):
                return [l.strip().split('JPEGImages/')[-1] for l in p.read_text().splitlines() if l.strip()]
            names=set(read(DATA/air/'train.txt'))
            other=read(RAW/air/'test.txt')
            part=json.load(f.extractfile(f'data/{air}_test/test.json'))
            for v in part.values():
                ses=v['orig_session']
                if air=='mavic2' and ses!='03':continue
                seq=ses+'/'+v['orig_sequence']
                if any(t.startswith(seq+'/') for t in other): continue
                images=sorted([name for name in names if name.startswith(seq+'/')],key=lambda p:int(Path(p).stem))
                n=len(images)
                assert n==len(v['t']) and n>=16,(air,seq,n,len(v['t']))
                pts=project(air,np.array(v['pos']),np.array(v['quat']))
                cross=((pts[:,1:]<0)|(pts[:,1:]>=[1920,1080])).any(axis=(1,2))
                for i in mid(n,16):
                    yield dict(air=air,seq=seq,idx=i,file=images[i],uniform=1,cross=int(cross[i]),reference=v['pos'][i]+v['quat'][i])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    opts=p.parse_args()
    records=list(pick())
    assert len(records)==464
    print('Records',len(records),flush=True)
    def run(i):
        rows=records[i::4]
        batch(rows,opts.fetch)
        check(rows,opts.fetch)
    with ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(run,range(4)))
    print(len(records),max(r['max_abs'] for r in records),max(abs(r['dt_labels']) for r in records))
    assert max(r['max_abs'] for r in records)<1e-6
    dump(records,HERE/'follow.csv')

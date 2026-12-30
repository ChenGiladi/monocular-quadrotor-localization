"""Compare raw pose labels with the CTU order and position for all scored images."""
from select_images import *
import requests
def check(rows,fetch):
    sess=None
    for row in rows:
        rel=(Path(row['air'])/'labels'/row['file']).with_suffix('.txt')
        assert not rel.is_absolute() and '..' not in rel.parts
        path=DATA/rel
        if not path.is_file() and fetch:
            for retry in range(4):
                try:
                    if sess is None:sess,url=get_session()
                    r=sess.get(url+rel.as_posix(),timeout=30)
                    r.raise_for_status()
                    assert np.loadtxt(io.BytesIO(r.content)).shape==(16,)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(r.content)
                    break
                except Exception as e:
                    print('retry',retry,rel,type(e).__name__,flush=True)
                    time.sleep(2**retry)
        fields=path.read_text().split()
        assert len(fields)==16
        row['label_sha']=sha(path.read_bytes())
        row['dt_labels']=int(fields[0])-int(fields[8])
        row['max_abs']=max(abs(float(x)-y) for x,y in zip(fields[9:],row.pop('reference')))
    if sess:sess.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    opts=p.parse_args()
    items=list(index())
    with tarfile.open(CTU/'internal/data_and_runs.tar.gz') as a:
        for model in ('phantom4','mavic2'):
            part=json.load(a.extractfile(f'data/{model}_test/test.json'))
            seqs={v['orig_session']+'/'+v['orig_sequence']:v for v in part.values()}
            for r in items:
                if r['air']==model:
                    v=seqs[r['seq']]
                    r['reference']=v['pos'][r['idx']]+v['quat'][r['idx']]
    with ThreadPoolExecutor(4) as ex:list(ex.map(lambda i:check(items[i::4],opts.fetch),range(4)))
    dump(items,HERE/'validated.csv')
    print(len(items),max(r['max_abs'] for r in items),max(abs(r['dt_labels']) for r in items))
    assert max(r['max_abs'] for r in items)<1e-6

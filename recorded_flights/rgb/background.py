"""Compute backgrounds for each airframe/session present in the test sample.
Each reference uses nine dual-train frames, independent of test RGB and poses.
"""
from sample_rgb import (CTU,DIR,RAW,DATA,sha,run,dump,get_session,mid,project,
                        argparse,tarfile,json,np,cv2,csv,Path,ThreadPoolExecutor)
def pick(fetch,cal=False):
    targets=sorted({(r['air'],r['seq'][:2]) for r in csv.DictReader((DIR/'planned.csv').open())})
    with tarfile.open(CTU/'internal/data_and_runs.tar.gz') as f:
        for air,ses in targets:
            train=DATA/air/'train.txt'
            if not train.exists() and fetch:
                with_session,url=get_session()
                r=with_session.get(url+air+'/train.txt',timeout=20)
                r.raise_for_status()
                with_session.close()
                train.parent.mkdir(exist_ok=True,parents=True)
                train.write_bytes(r.content)
            assert sha(train.read_bytes())=={'phantom4':'2f73d45b6824c35be68ef6a43e2b58c5578bb885cff15c781ecebff227de715a','mavic2':'66088373b8d1b0a53f546527b5b81c2a127774af3178c804657c9c14e9c131e7'}[air]
            def ids(p):
                return {l.strip().split('JPEGImages/')[-1] for l in p.read_text().splitlines() if l.strip()}
            tr=ids(train)
            te=ids(RAW/air/'test.txt')
            assert not tr.intersection(te)
            part=json.load(f.extractfile(f'data/{air}_train/train.json'))
            eligible={}
            for v in part.values():
                seq=v['orig_session']+'/'+v['orig_sequence']
                if v['orig_session']!=ses:continue
                names=sorted((t for t in tr if t.startswith(seq+'/')),key=lambda p:int(Path(p).stem))
                if not names:continue
                assert not any(t.startswith(seq+'/') for t in te)
                assert len(names)==len(v['t'])
                eligible[seq]=names,v
            ndon=3 if (air,ses)==('phantom4','03') else 9
            seqs=sorted(eligible)[ndon:ndon+8] if cal else sorted(eligible)[:ndon]
            assert len(seqs)>=2
            for i,seq in enumerate(seqs):
                names,v=eligible[seq]
                total=8 if cal else 9
                count=total//len(seqs)+int(i<total%len(seqs))
                for j in mid(len(names),count):
                    points=project(air,np.array(v['pos'][j:j+1]),np.array(v['quat'][j:j+1]))[0]
                    edge=((points[1:]<0)|(points[1:]>=[1920,1080])).any()
                    yield dict(air=air,seq=seq,idx=j,file=names[j],sample=('calibration' if cal else 'train'),cross=int(edge)),v['pos'][j]+v['quat'][j],points
def background(rows):
    dest=DIR/'internal'
    keys=sorted(set((r['air'],r['seq'][:2]) for r in rows))
    for air,ses in keys:
        selected=[DATA/air/'JPEGImages'/r['file'] for r in rows if r['air']==air and r['seq'][:2]==ses]
        assert len(selected)==9
        images=np.stack([cv2.imread(str(p)) for p in selected])
        med=np.partition(images,4,axis=0)[4]
        assert cv2.imwrite(str(dest/f'bg_{air}_{ses}.png'),med)
        print('saved',air,ses,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--calibration',action='store_true')
    opts=p.parse_args()
    tag='calibration' if opts.calibration else 'train'
    items=list(pick(opts.fetch,opts.calibration))
    dump([a for a,b,c in items],DIR/f'{tag}_planned.csv')
    count=4
    with ThreadPoolExecutor(count) as ex:
        output=list(ex.map(lambda chunk:run(chunk,opts.fetch),[items[j::count] for j in range(count)]))
    rows=sorted(sum(output,[]),key=lambda x:(x['air'],x['seq'],x['idx']))
    dump(rows,DIR/f'{tag}_manifest.csv')
    assert all(r['pose_max_abs']<1e-5 and r['projection_max_px']<.1 for r in rows)
    print('verified',len(rows))
    if not opts.calibration: background(rows)

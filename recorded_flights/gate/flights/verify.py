"""Verify selected RGB timings and camera-space marker directions from the C3D source."""
import csv,math,zlib,hashlib,json,sys
import numpy as np
import cv2,ezc3d
from pathlib import Path
from fetch import BASE,OUT,Prefix,IDS
import py7zr
def rows(file):
    with file.open() as f:return list(csv.DictReader(f))
def table(name):
    return rows(BASE/(name+'.csv'))
def verify_members(seqs):
    sums={}
    with Prefix() as inp,py7zr.SevenZipFile(inp,'r') as z:
        for item in z.list():
            f=item.filename
            if not any(f.startswith('Real_Data/'+seq+'/') for seq in seqs) or not f.endswith(('.avi','.csv','.c3d')):continue
            p=OUT/f
            assert p.stat().st_size==item.uncompressed
            digest=hashlib.sha256()
            crc=0
            with p.open('rb') as fp:
                while block:=fp.read(2*2**20):
                    digest.update(block)
                    crc=zlib.crc32(block,crc)
            assert crc==item.crc32
            sums[f]=digest.hexdigest()
    assert len(sums)==10*len(seqs)
    return sums
def project(x,v):
    rot=v[4:7];theta=np.linalg.norm(rot);u=rot/theta
    p=x*math.cos(theta)+np.cross(u,x)*math.sin(theta)+u*np.dot(u,x)*(1-math.cos(theta))+.001*v[1:4]
    xx,yy=p[:2]/p[2]
    a,b,k,t=v[10:14]
    r2=xx*xx+yy*yy
    scale=1+a*r2+b*r2*r2
    uv=v[7]*np.array([xx*scale+2*k*xx*yy+t*(r2+2*xx*xx),yy*scale+k*(r2+2*yy*yy)+2*t*xx*yy])+v[8:10]
    return p,uv
def verify_tables(seqs):
    accepted=table('selection')
    masks=table('manifest')
    backgrounds=table('backgrounds')
    assert len(accepted)==128*len(seqs)
    key=lambda a:(a['recording'],a['seq'],int(a['idx']))
    sel={key(a):a for a in accepted if a['status']=='accepted'}
    bg={(a['recording'],a['seq']):set(map(int,a['indices'].split())) for a in backgrounds}
    assert len(sel)*7==len(masks)
    assert len({(key(a),a['fraction'],a['keep']) for a in masks})==len(masks)
    for seq in seqs:
        src=OUT/'Real_Data'/seq
        c3d=ezc3d.c3d(str(src/(seq+'.c3d')))
        labels=c3d['parameters']['POINT']['LABELS']['value']
        cams={str(int(v[0])):v for v in np.loadtxt(src/'cameras_calibration.csv',delimiter=';',skiprows=1)}
        for cam in cams:
            times={key(a)[2] for a in accepted if key(a)[:2]==(seq,cam)}
            assert len(times)==32 and len(bg[(seq,cam)])==15 and not times&bg[(seq,cam)]
        for a in masks:
            if a['recording']!=seq:continue
            original=sel[key(a)]
            ids=[i for i,k in enumerate(labels) if a['target']=='single' or k.split(':')[0]==a['target']]
            assert len(ids)>=4
            i=int(a['idx'])
            x=np.mean(c3d['data']['points'][:3,ids,4*i],axis=1)/1000.
            xyz,uv=project(x,cams[a['seq']])
            np.testing.assert_allclose(xyz,list(map(float,[a['ref_x'],a['ref_y'],a['ref_z']])),rtol=1e-11,atol=1e-12)
            center=np.array([int(a['box_x'])+int(a['box_w'])/2,int(a['box_y'])+int(a['box_h'])/2])
            assert abs(np.linalg.norm(uv-center)-float(original['gap_px']))<.00001
            if a['returned']=='1':
                u,w=float(a['u']),float(a['w'])
                d=u-(w-1)/2-int(a['lo'])
                e=int(a['hi'])-1-u-(w-1)/2
                assert abs(float(a['left_gap'])-d)<1e-9 and abs(float(a['right_gap'])-e)<1e-9
                assert int(a['contact'])==int(e<=5+1e-9)-int(d<=5+1e-9)
                assert int(a['touch'])==abs(int(a['contact']))
    print('Reference directions and crop geometry match',len(sel),'camera windows and',len(masks),'views')
if __name__=='__main__':
    seqs=sys.argv[1:] or IDS
    assert verify_members(seqs)==json.loads((BASE/'sources.json').read_text())
    verify_tables(seqs)


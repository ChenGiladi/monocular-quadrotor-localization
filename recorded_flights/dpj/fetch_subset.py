"""Fetch only the solid-block prefix required by DPJAIT real flights R02, R03."""
from pathlib import Path
import io,time,urllib.request as u
import py7zr,zlib
ROOT=Path("internal")
URL='https://zenodo.org/api/records/14748573/files/DPJAIT.7z/content'
SIZE=15654086048
SOURCES=['R02_D1','R03_D1']
CACHE=ROOT/'cache'
CACHE.mkdir(parents=True,exist_ok=True)

class Prefix(io.RawIOBase):
    def __init__(self):
        self.pos=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,off,whence=0):
        self.pos=off+[0,self.pos,SIZE][whence]
        return self.pos
    def read(self,n=-1):
        if n<0 or n>128*2**20: raise ValueError(n)
        n=min(n,SIZE-self.pos)
        if n<=0:return b''
        st=self.pos
        assert st+n<=640*2**20 or st>=SIZE-2**20,(st,n)
        end=min(SIZE,st+n)
        out=[]
        while st<end:
            if st>=SIZE-2**20:
                a,b=SIZE-2**20,SIZE
            elif st<131072:
                a,b=0,131072
            else:
                a=((st-131072)//(32*2**20))*(32*2**20)+131072
                b=min(640*2**20,a+32*2**20)
            path=CACHE/f'{a}_{b}.part'
            if not path.exists():
                print('fetch',a,b,flush=True)
                req=u.Request(URL,headers={'Range':f'bytes={a}-{b-1}','User-Agent':'Quadrotor-Research/1.0 (real drone measurement subset)'})
                with u.urlopen(req,timeout=100) as f:
                    assert f.status==206 and f.headers.get('Content-Range')==f'bytes {a}-{b-1}/{SIZE}',(f.status,f.headers)
                    raw=f.read(b-a)
                assert len(raw)==b-a
                path.write_bytes(raw)
                time.sleep(0.5)
            assert path.stat().st_size==b-a
            with open(path,'rb') as fh:
                fh.seek(st-a)
                out.append(fh.read(min(b,end)-st))
            st=min(b,end)
        self.pos=end
        return b''.join(out)
if __name__=='__main__':
    out=ROOT/'data'
    out.mkdir(exist_ok=True)
    with py7zr.SevenZipFile(Prefix(),'r') as z:
        wanted=[f for f in z.list() if (any(f.filename.startswith('Real_Data/'+s+'/') and f.filename.endswith(('.csv','.c3d','.avi')) for s in SOURCES) or f.filename in ['Additional_Files/dl_data-ReadMe.txt','Real_Data/cameras_specification.csv','ReadMe.txt'])]
        print([f.filename for f in wanted],flush=True)
        for f in wanted:
            assert (out/f.filename).resolve().is_relative_to(out.resolve())
        z.extract(path=out,targets=[f.filename for f in wanted])
    for f in wanted:
        b=(out/f.filename).read_bytes()
        assert len(b)==f.uncompressed and zlib.crc32(b)==f.crc32
        print('verified',f.filename,len(b),hex(f.crc32))

"""Retrieve the four-camera DPJAIT recordings for the held-out recordings test."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,hashlib,time,json,zlib,urllib.request
from http.client import HTTPException
import py7zr
BASE=Path(__file__).resolve().parent
C=BASE/'internal/cache'
OLD=BASE.parents[1]/'dpj/internal/cache'
OUT=BASE/'internal/data'
URL='https://zenodo.org/api/records/14748573/files/DPJAIT.7z/content'
SIZE=15654086048
IDS=['R04_D2']
M=2**20
BLOCK=32*M
OFF=131072
def path(a,b):
  fn=f'{a}_{b}.part'
  return OLD/fn if (OLD/fn).exists() else C/fn
def get(a,b):
  dest=path(a,b)
  if dest.exists():
    assert dest.stat().st_size==b-a
    return dest
  for trial in range(6):
    try:
      req=urllib.request.Request(URL,headers={'Range':f'bytes={a}-{b-1}','User-Agent':'Quadrotor-Research/1.0 (real drone measurement subset)'})
      with urllib.request.urlopen(req,timeout=150) as f:
        if f.status!=206 or f.headers.get('Content-Range')!=f'bytes {a}-{b-1}/{SIZE}':
          raise IOError(str((f.status,f.headers.get('Content-Range'))))
        data=f.read(b-a)
        if len(data)!=b-a:
          raise IOError('short response')
      dst=dest.with_suffix('.tmp')
      dst.write_bytes(data)
      dst.replace(dest)
      return dest
    except (OSError, HTTPException) as e:
      print('retry',trial,a,b,str(e),flush=True)
      if trial>=5:raise
      time.sleep(3*(2**trial))
class Prefix(io.RawIOBase):
  def __init__(self):
    self.pos=0
    self.last=None
    self.prefetch={}
    self.pool=ThreadPoolExecutor(4)
    self.begin=time.monotonic()
  def seekable(self):return True
  def readable(self):return True
  def tell(self):return self.pos
  def seek(self,off,whence=0):
    self.pos=off+[0,self.pos,SIZE][whence]
    return self.pos
  def read(self,n=-1):
    if n<0 or n>128*M:raise ValueError(n)
    n=min(n,SIZE-self.pos)
    if n<=0:return b''
    st=self.pos
    end=st+n
    out=[]
    while st<end:
      if st>=SIZE-M:a,b=SIZE-M,SIZE
      elif st<OFF:a,b=0,OFF
      else:
        a=((st-OFF)//BLOCK)*BLOCK+OFF
        b=min(a+BLOCK,SIZE)
      if self.last is not None and self.last[0]==a:
        out.append(self.last[1][st-a:min(b,end)-a])
        st=min(b,end)
        continue
      if st>=OFF and st<SIZE-M:
        for i in range(4):
          x=a+i*BLOCK
          if x<OFF or x>=SIZE:break
          if x>=OFF+78*BLOCK:break
          if x not in self.prefetch and not path(x,min(x+BLOCK,SIZE)).is_file():
            self.prefetch[x]=self.pool.submit(get,x,min(x+BLOCK,SIZE))
      file=self.prefetch[a].result() if a in self.prefetch else get(a,b)
      if a>=OFF:print('MiB',a//M,'elapsed',int(time.monotonic()-self.begin),flush=True)
      self.last=(a,file.read_bytes())
      out.append(self.last[1][st-a:min(b,end)-a])
      st=min(b,end)
    self.pos=end
    return b''.join(out)
  def close(self):
    self.pool.shutdown(wait=True)
    super().close()
def check(info):
  h=hashlib.sha256();crc=0
  p=OUT/info.filename
  assert p.stat().st_size==info.uncompressed,p
  with p.open('rb') as f:
    while block:=f.read(2*M):
      h.update(block)
      crc=zlib.crc32(block,crc)
  assert crc==info.crc32
  return h.hexdigest()
def fetch():
  OUT.mkdir(exist_ok=True,parents=True)
  C.mkdir(exist_ok=True,parents=True)
  with Prefix() as reader,py7zr.SevenZipFile(reader,'r') as z:
    wanted=[a for a in z.list() if any(a.filename.startswith('Real_Data/'+i+'/') for i in IDS) and a.filename.endswith(('.avi','.c3d','.csv'))]
    assert len(wanted)==10
    names=[a.filename for a in wanted]
    print('archive',len(wanted),sum(a.uncompressed for a in wanted),'bytes',z.header.main_streams.packinfo.packsizes,flush=True)
    assert all((OUT/n).resolve().is_relative_to(OUT.resolve()) for n in names)
    if not all((OUT/n).is_file() and (OUT/n).stat().st_size==a.uncompressed for n,a in zip(names,wanted)):
      z.extract(path=OUT,targets=names)
  sums={i.filename:check(i) for i in wanted}
  ref=BASE/'sources.json'
  if ref.exists():assert json.loads(ref.read_text())==sums
  else:ref.write_text(json.dumps(sums,indent=2,sort_keys=True)+'\n')
  print('Verified',len(wanted),'members')
if __name__=='__main__':fetch()


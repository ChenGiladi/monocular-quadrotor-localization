"""Download two ETH videos and their image labels at a pinned, verified revision."""
from pathlib import Path
import hashlib
import requests
import zipfile

BASE=Path(__file__).resolve().parent
CACHE=BASE/'internal'
PIN='2c857c97be71834d0791ae8ee4984ffb62b7680a'
CAL='calibration/sony5n_1920x1080/sony5n_1920x1080.json'
FILES={
    CAL:'6b6d49f8f82206e8979188f8af845f579c72ae3d',
    'dataset1/cam3/cam3.zip':'a142d40d37d43df87e1583fc4c1850d045d64c01',
    'dataset1/detections/cam3.txt':'cc7461e0e0ffe627d7540fb87c2e6b6f6e850623',
    'dataset2/cam3/cam3.zip':'d488350a7cf7d3e9fc46dc6cb00f2b76b6667220',
    'dataset2/detections/cam3.txt':'13e99d9f14db4d574057ceabe436a5f7d783b6a9'
}
for k in (1,2):
    FILES[f'dataset{k}/README.md']='b682991bccf7beeff78d1411aef49982c88ad0c4'
    FILES[f'dataset{k}/cameras.txt']='8a3c08d2f3ec3237a93a19d4c08d72d3a27348a9'

def check(name,fetch=False):
    dest=CACHE/name
    if dest.exists():data=dest.read_bytes()
    elif fetch:
        response=requests.get(f'https://raw.githubusercontent.com/CenekAlbl/drone-tracking-datasets/{PIN}/{name}',timeout=180)
        response.raise_for_status()
        data=response.content
    else:raise FileNotFoundError(dest)
    if hashlib.sha1(b'blob %d'%len(data)+b'\0'+data).hexdigest()!=FILES[name]:
        raise ValueError('Unexpected content '+name)
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(data)
    return dest

def video(k):
    p=check(f'dataset{k}/cam3/cam3.zip')
    with zipfile.ZipFile(p) as z:
        assert z.namelist()==['cam3.mp4']
        data=z.read('cam3.mp4')
    out=p.with_suffix('.mp4')
    if not out.exists():out.write_bytes(data)
    if out.read_bytes()!=data:raise ValueError('Different source video '+str(k))
    return out

if __name__=='__main__':
    for item in FILES:
        print(item,hashlib.sha256(check(item,True).read_bytes()).hexdigest(),flush=True)
    for k in (1,2):
        print('Recording',k,hashlib.sha256(video(k).read_bytes()).hexdigest(),flush=True)


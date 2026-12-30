"""Download only camera 5 from ETH Dataset 3 at the same revision as the labels.
Run check_references.py --fetch first. External data licensed CC BY-NC-SA 4.0.
"""
from pathlib import Path
import hashlib
import requests
import struct
import zlib
from check_references import DATA, PIN
from trial_images import VIDEO

PARTS=[('dataset3/cam5/cam5.z01', 'e039336c2b3aba1e68d131548b2660a6399a690c'), ('dataset3/cam5/cam5.z02', '84178afd0278044f3f6f206f8ea758094a0e6fa3'), ('dataset3/cam5/cam5.z03', '583188934008c3e970abc48d8f0929e164a98319'), ('dataset3/cam5/cam5.z04', '95225f7cbd8a04c351de5b7008eab5401ea6d830'), ('dataset3/cam5/cam5.z05', '3074c9e99258a3770cf80abbdf6c6fc860565926'), ('dataset3/cam5/cam5.zip', '99581addd8758046f1c082f03131c87d1332afe3')]
def fetch():
    VIDEO.parent.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name,sha in PARTS:
        dst=DATA/name
        paths.append(dst)
        if not dst.is_file():
            r=requests.get(f'https://raw.githubusercontent.com/CenekAlbl/drone-tracking-datasets/{PIN}/{name}',timeout=180)
            r.raise_for_status()
            data=r.content
        else:
            data=dst.read_bytes()
        assert hashlib.sha1(b'blob %d'%len(data)+b'\0'+data).hexdigest()==sha
        if not dst.is_file():
            dst.write_bytes(data)
    return paths

def extract(paths):
    if VIDEO.exists():
        with VIDEO.open('rb') as f:
            crc=0
            while b:=f.read(2**20):
                crc=zlib.crc32(b,crc)
            assert f.tell()==592563999 and crc==3807874057, 'Existing video differs from the release'
        return
    d=zlib.decompressobj(-15)
    crc=0
    with VIDEO.open('xb') as out:
        for i,p in enumerate(paths):
            with p.open('rb') as inp:
                if i==0:
                    hdr=inp.read(34)
                    assert hdr[4:8]==b'PK\x03\x04'
                    expected,csize,size,n,m=struct.unpack('<IIIHH',hdr[18:34])
                    assert (expected,size)==(3807874057,592563999)
                    assert inp.read(n)==b'cam5.mp4'
                    inp.read(m)
                while b:=inp.read(2**20):
                    chunk=d.decompress(b)
                    out.write(chunk)
                    crc=zlib.crc32(chunk,crc)
        assert crc==expected and out.tell()==size and d.eof

if __name__=='__main__':
    extract(fetch())


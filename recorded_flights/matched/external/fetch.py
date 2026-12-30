"""Read R01_D2 from DPJAIT v6's solid prefix. Python 3.12 with dpj requirements."""
from pathlib import Path
import zlib
import sys
import hashlib
import json

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
DPJ=ROOT/'dpj'
sys.path.insert(0,str(DPJ))
# fetch_subset uses its current working directory for the cache.
import fetch_subset as source
source.CACHE=DPJ/'internal/cache' if (DPJ/'internal/cache').exists() else BASE/'internal/cache'
source.CACHE.mkdir(parents=True,exist_ok=True)
OUT=BASE/'internal/data'


def fetch():
    OUT.mkdir(exist_ok=True,parents=True)
    with source.py7zr.SevenZipFile(source.Prefix(),'r') as z:
        wanted=[a for a in z.list() if a.filename.startswith('Real_Data/R01_D2/') and a.filename.endswith(('.avi','.c3d','.csv'))]
        assert len(wanted)==10,len(wanted)
        names=[a.filename for a in wanted]
        print(names,flush=True)
        assert all((OUT/n).resolve().is_relative_to(OUT.resolve()) for n in names)
        if not all((OUT/n).is_file() for n in names):
            z.extract(path=OUT,targets=names)
    sums={}
    for a in wanted:
        b=(OUT/a.filename).read_bytes()
        assert len(b)==a.uncompressed and zlib.crc32(b)==a.crc32
        sums[a.filename]=hashlib.sha256(b).hexdigest()
    ref=BASE/'sources.json'
    if ref.exists():
        assert json.loads(ref.read_text())==sums
    else:
        ref.write_text(json.dumps(sums,indent=2,sort_keys=True)+'\n')
    print('Verified',len(wanted),'R01_D2 members')


if __name__=='__main__':fetch()


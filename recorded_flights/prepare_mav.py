"""Get the public MAV6D lists and precomputed pose archive. No image data in package."""
import sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'rgb'))
from sample_rgb import get_session,sha,CTU,RAW
def put(s,url,f,digest):
    if f.is_file():
        if sha(f.read_bytes())!=digest:raise ValueError('Check version of '+str(f))
        return
    r=s.get(url,timeout=90)
    r.raise_for_status()
    if sha(r.content)!=digest:raise ValueError('Unexpected release or download page. See README for manual input locations.')
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_bytes(r.content)
    print('Verified',f.name)
archive=CTU/'internal/data_and_runs.tar.gz'
if sha(archive.read_bytes()) != 'bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006':
    raise ValueError('Unexpected CTU archive. See README.md.')
s,url=get_session()
try:
    for air,digest in [('phantom4','591ed6e2ba583a25b9c7be22ee18520c9151683579f964933893c4ddfb9cd311'),('mavic2','c41847067c4cb882fc0b6835aab43500884206c6f454718eac4deb8a11d27601')]:
        put(s,url+air+'/test.txt',RAW/air/'test.txt',digest)
finally:s.close()

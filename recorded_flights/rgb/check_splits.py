"""Check disjointness of the three MAV6D pilot sets at the flight and file level."""
from pixel_audit import rows
import itertools
import csv
def main():
    panels={f:rows(f) for f in ('manifest.csv','train_manifest.csv','calibration_manifest.csv')}
    sets={}
    for name,batch in panels.items():
        flights={(r['air'],r['seq']) for r in batch}
        digests={r['JPEGImages_sha256'] for r in batch}
        assert len(digests)==len(batch)
        assert all(float(r['pose_max_abs'])==0 and float(r['projection_max_px'])<.0011 and r['timestamp_agree']=='1' for r in batch)
        print(name,len(flights),'flights',len(batch),'images')
        sets[name]=flights,digests
    for first,second in itertools.combinations(sets,2):
        a,b=sets[first]
        c,d=sets[second]
        assert not a&c and not b&d
    print('No duplicate flight or image across panels')
if __name__=='__main__':main()

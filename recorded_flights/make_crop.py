"""Prepare the 25 Hz DPJAIT crop from R02_D1, camera 55260362. Requires FFmpeg."""
from pathlib import Path
import shutil, subprocess,sys
def main():
    raw=Path(sys.argv[1])
    out=Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    if (out/'R02_D1.mp4').exists() or (out/'detector.csv').exists():
        raise FileExistsError('Use an empty output folder.')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',str(raw/'55260362.avi'),
        '-vf','crop=960:540:800:500','-an','-c:v','libx264','-preset','fast','-crf','16',
        '-threads','4','-pix_fmt','yuv420p',str(out/'R02_D1.mp4')],check=True)
    shutil.copyfile(raw/'dl_data/55260362.csv',out/'detector.csv')
if __name__=='__main__':main()

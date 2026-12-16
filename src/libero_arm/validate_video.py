"""Decode every MP4 and independently record its dimensions, runtime, frame count and digest."""
from pathlib import Path
import subprocess as sp
import hashlib,json,csv
files=sorted(Path('movies').glob('*.mp4'))+[Path('highlights.mp4')]
assert len(files)==28
rows=[]
for file in files:
    assert not file.name.endswith('part.mp4')
    meta=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v','-of','json','-show_streams',str(file)]))['streams'][0]
    assert (meta['width'],meta['height'],meta['codec_name'],meta['r_frame_rate'])==(1600,900,'h264','25/1')
    sp.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','3','-i',str(file),'-f','null','-'],check=True)
    rows.append(dict(file=str(file),frames=meta['nb_frames'],seconds=meta['duration'],
        sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    print('DECODED',file,flush=True)
with open('video_audit.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

"""Short montage of six adapted trials. Preserve video timestamps and all labels."""
from pathlib import Path
import subprocess
p=Path('movies/reel.txt')
p.write_text(''.join(f"file '{key}.mp4'\n" for key in
    ['adapt1_4008','adapt1_4037','adapt2_4038','adapt2_4014','adapt3_4021','adapt3_4034']))
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','concat','-safe','0','-i',str(p),'-c','copy',
                '-movflags','+faststart','highlights.mp4'],check=True)

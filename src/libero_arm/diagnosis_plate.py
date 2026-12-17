"""Re-score endpoints inside the plate rim and compute Cartesian and radial MSE."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    temporary=path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def score(row, radius):
    x,y=float(row['dx_mm']),float(row['dy_mm'])
    radial2=x*x+y*y
    assert np.isclose(np.sqrt(radial2),float(row['distance_mm']),atol=1.e-7)
    inside=radial2<=radius**2
    physical=inside and all(row[name] in ('True',True)
                            for name in ('plate_contact','libero_on','released','stable'))
    return dict(row, plate_radius_mm=radius, inside_plate=inside, settled_on_plate=physical,
                sq_error_x_mm2=x*x, sq_error_y_mm2=y*y, sq_error_radial_mm2=radial2)


def aggregate(rows):
    summaries=[]
    groups=defaultdict(list)
    for row in rows:
        groups[row['condition'],row['dataset'],'all'].append(row)
        groups[row['condition'],row['dataset'],row['object']].append(row)
        groups[row['condition'],'all','all'].append(row)
    for (condition,dataset,obj),trials in sorted(groups.items(), key=lambda item: tuple(map(str,item[0]))):
        n=len(trials)
        mx,my=(float(np.mean([r[key] for r in trials]))
               for key in ('sq_error_x_mm2','sq_error_y_mm2'))
        hits=sum(r['inside_plate'] for r in trials)
        settled=sum(r['settled_on_plate'] for r in trials)
        contacts=sum(r['grasped'] in ('True',True) for r in trials)
        lifts=sum(float(r['lift_mm'])>20. for r in trials)
        summaries.append(dict(condition=condition,dataset=dataset,object=obj,n=n,
                              hits=hits,hit_rate_pct=100*hits/n,settled_hits=settled,
                              settled_rate_pct=100*settled/n,
                              bilateral_contact=contacts,lifts_above_20mm=lifts,
                              mse_x_mm2=mx,mse_y_mm2=my,mse_xy_mm2=(mx+my)/2,
                              mse_radial_mm2=mx+my,rmse_radial_mm=np.sqrt(mx+my),
                              mean_distance_mm=float(np.mean([float(r['distance_mm']) for r in trials]))))
    return summaries


def run(folder, radius, inputs):
    rows=[score(row,radius) for path in inputs for row in read(path)]
    assert rows and len({(r['condition'],r['dataset'],r['scene']) for r in rows})==len(rows)
    for row in rows:
        assert row['inside_plate'] or row['success'] not in (True,'True')
    write(folder/'plate-episodes.csv',rows)
    summary=aggregate(rows)
    write(folder/'plate-summary.csv',summary)
    print('PLATE_VERIFIED',len(rows),len(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--radius-mm',type=float,required=True)
    parser.add_argument('--extra',nargs='*',type=Path,default=[])
    args=parser.parse_args()
    run(args.folder,args.radius_mm,[args.folder/'episodes.csv',*args.extra])

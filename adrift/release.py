
"""Export small, hash-addressed public research bundles with attribution."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pyproj import Geod
from adrift.evaluation import select, atomic_json

ROOT=Path(__file__).resolve().parent.parent
PUBLIC=ROOT/"web/public/bundles"
GEO=Geod(ellps="WGS84")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="physics")
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--particles",type=int,default=1024)
    args=p.parse_args()
    import torch
    torch.set_num_threads(1)
    source=ROOT/"data/v2/dev.npz"
    if not source.exists():
        source=ROOT/"data/val.npz"
    with np.load(source) as d:
        data=dict(d)
    from forecast import predict as v1_predict
    cases=[]
    PUBLIC.mkdir(parents=True,exist_ok=True)
    eligible=np.arange(len(data["id"]))
    if "wind_mask" in data and data["wind_mask"].all(axis=1).any():
        eligible=eligible[data["wind_mask"].all(axis=1)]
    subset={k:v[eligible] for k,v in data.items()}
    for local_index in select(subset,args.count):
        i=int(eligible[local_index])
        xy=data["xy"][i]
        lat,lon=float(data["lat"][i]),float(data["lon"][i])
        stamp=int(data["time"][i])
        key=f"{int(data['id'][i])}-{stamp}"
        seed=7291+i
        if args.model in ("physics","tcn","damped","stationary","velocity","boosted"):
            cloud=v1_predict(xy[:48],lat,lon,stamp,args.model,args.particles,seed)
        else:
            from adrift.model import predict
            cloud=predict(xy[:48],lat,lon,stamp,data["strain"][i],data["wind"][i],
                          data["wind_mask"][i],args.model,args.particles,seed)
        bits=cloud.astype("<f4").tobytes()
        path=PUBLIC/(key+".bin")
        path.write_bytes(bits)
        x,y=xy[:48].T
        lons,lats,_=GEO.fwd(np.full(48,lon),np.full(48,lat),np.degrees(np.arctan2(x,y)),np.hypot(x,y)*1000)
        case=dict(id=key,wmo=int(data["id"][i]),time=stamp,lat=lat,lon=lon,
                  track=np.column_stack((lons,lats)).tolist(),file=key+".json")
        details=dict(**case,history=xy[:48].tolist(),truth=xy[48:].tolist(),
                     particles=len(cloud),pathsFile=path.name,sha256=hashlib.sha256(bits).hexdigest(),
                     model=args.model,seed=seed,source=source.relative_to(ROOT).as_posix(),
                     wind=data["wind"][i].tolist() if "wind" in data and np.isfinite(data["wind"][i]).all() else None,
                     wind_mask=data["wind_mask"][i].tolist() if "wind_mask" in data else None)
        atomic_json(PUBLIC/case["file"],details)
        cases.append(case)
    atomic_json(PUBLIC/"catalog.json",cases)
    atomic_json(PUBLIC/"legacy-results.json",json.loads((ROOT/"artifacts/results.json").read_text()))
    for split in ("dev","confirm","extra"):
        source=ROOT/"artifacts/v2"/(split+"-results.json")
        if source.exists():
            atomic_json(PUBLIC/(split+"-results.json"),json.loads(source.read_text()))
    controls=ROOT/"artifacts/v2/development-controls.json"
    if controls.exists():
        summary=json.loads(controls.read_text())
        summary.pop("rows",None)
        atomic_json(PUBLIC/"development-controls.json",summary)
    (PUBLIC/"NOTICE.txt").write_text((ROOT/"NOTICE").read_text(encoding="utf8"),encoding="utf8")
    print("Exported",len(cases),"historical development cases",args.model)


if __name__=="__main__":
    main()

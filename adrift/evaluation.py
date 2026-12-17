
"""Versioned archived-fix evaluation for ADRIFT 2.0."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = ROOT / "experiments/protocols/confirmatory.json"
OUT = ROOT / "artifacts/v2"
SEED = 7291


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def select(data, limit):
    chosen = {}
    for i in sorted(range(len(data["id"])), key=lambda i: hashlib.sha256(
            f"{data['id'][i]}:{data['time'][i]}".encode()).digest()):
        chosen.setdefault(int(data["id"][i]), i)
    return list(chosen.values())[:limit]


def forecast_metrics(paths, truth):
    center = paths.mean(0)
    err = np.linalg.norm(center-truth,axis=-1)
    centered = paths-center
    cov = np.einsum("nhi,nhj->hij",centered,centered)/(len(paths)-1)
    cov += np.eye(2)*1e-7
    delta = truth-center
    mahal=np.einsum("hi,hij,hj->h",delta,np.linalg.inv(cov),delta)
    energy=np.linalg.norm(paths-truth,axis=-1).mean()-.5*np.linalg.norm(paths[::2]-paths[1::2],axis=-1).mean()
    full_energy=(np.linalg.norm((paths-truth).reshape(len(paths),-1),axis=1).mean()-
                 .5*np.linalg.norm((paths[::2]-paths[1::2]).reshape(len(paths)//2,-1),axis=1).mean())
    variogram=[]
    for lag in (1,3,6,12,24):
        obs=np.abs(truth[lag:]-truth[:-lag])**.5
        pred=(np.abs(paths[:,lag:]-paths[:,:-lag])**.5).mean(0)
        variogram.append(np.mean((obs-pred)**2))
    return dict(ade=float(err.mean()),fde=float(err[-1]),energy=float(energy),
                full_energy=float(full_energy),variogram=float(np.mean(variogram)),
                area90=float((np.pi*4.60517*np.sqrt(np.linalg.det(cov))).mean()),
                **{f"h{h}":float(err[h-1]) for h in (6,12,24,36)},
                **{f"coverage{p}":float((mahal<=-2*np.log(1-p/100)).mean()) for p in (50,80,90,95)})


def interval(values, blocks=None):
    arr=np.asarray(values,dtype=float)
    rng=np.random.default_rng(SEED)
    if blocks is None:
        boot=rng.choice(arr,(5000,len(arr))).mean(1)
    else:
        labels=np.unique(blocks)
        groups=[arr[np.asarray(blocks)==label] for label in labels]
        counts=np.array([len(group) for group in groups])
        sums=np.array([group.sum() for group in groups])
        indices=rng.integers(len(groups),size=(5000,len(groups)))
        boot=sums[indices].sum(1)/counts[indices].sum(1)
    lower,upper=np.quantile(boot,[.025,.975])
    return dict(mean=float(arr.mean()),low=float(lower),high=float(upper))


def atomic_json(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def run(split,models,primary,limit):
    import torch
    from adrift.model import predict
    from adrift.planning_eval import evaluate_case
    torch.set_num_threads(1)
    path=ROOT/"data/v2"/(split+".npz")
    with np.load(path) as source:
        data=dict(source)
    indices=select(data,limit)
    files=[PROTOCOL,path,Path(__file__),ROOT/"adrift/planning.py",ROOT/"adrift/planning_eval.py",ROOT/"adrift/model.py"]
    files += sorted(f for f in (OUT/"models").glob("*") if f.is_file() and f.suffix in (".pt",".pkl",".json",".npz"))
    freeze=dict(split=split,indices=indices,models=models,primary=primary,seed=SEED,
                hashes={str(f.relative_to(ROOT)):sha(f) for f in files})
    key=hashlib.sha256(json.dumps(freeze,sort_keys=True).encode()).hexdigest()[:16]
    folder=OUT/"runs"/key
    atomic_json(folder/"freeze.json",freeze)
    rows=[]
    start=time.perf_counter()
    with threadpool_limits(1):
        for j,i in enumerate(indices):
            output=folder/f"{i}.json"
            if not output.exists():
                xy=data["xy"][i]
                measured={}
                selected=None
                for model in models:
                    path_samples=predict(xy[:48],data["lat"][i],data["lon"][i],data["time"][i],
                                         data["strain"][i],data["wind"][i],data["wind_mask"][i],
                                         model,512,SEED+i)
                    measured[model]=forecast_metrics(path_samples,xy[48:])
                    if model==primary:
                        selected=path_samples
                planning=evaluate_case(selected,xy[48:],SEED+i)
                result=dict(index=i,wmo=int(data["id"][i]),time=int(data["time"][i]),
                            lat=float(data["lat"][i]),lon=float(data["lon"][i]),
                            wind_coverage=float(np.mean(data["wind_mask"][i])),
                            models=measured,planning=planning)
                atomic_json(output,result)
            rows.append(json.loads(output.read_text()))
            if j%16==0:print(j,len(indices),round(time.perf_counter()-start,1),flush=True)
    summaries={m:{k:float(np.mean([r["models"][m][k] for r in rows]))
                 for k in rows[0]["models"][m]} for m in models}
    keys=rows[0]["planning"]
    scores={k:interval([r["planning"][k]["score"] for r in rows]) for k in keys}
    primary_diff=[r["planning"]["adaptive_coherent"]["score"]-r["planning"]["fixed_coherent"]["score"] for r in rows]
    blocks=[f"{r['time']//(86400*30)}:{int((r['lat']+90)//20)}:{int((r['lon']+180)//30)}" for r in rows]
    result=dict(run=key,split=split,count=len(rows),models=summaries,planning=scores,
                primary=interval(primary_diff),cluster_sensitivity=interval(primary_diff,blocks),
                actual_cost={k:{name:float(np.mean([r["planning"][k][name] for r in rows]))
                               for name in ("expected_km","all_miss_km","expected_steps","query_rate")} for k in keys},
                wind_coverage=float(np.mean([r["wind_coverage"] for r in rows])))
    atomic_json(folder/"results.json",result)
    atomic_json(OUT/f"{split}-results.json",result)
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=("dev","confirm","extra"),default="dev")
    parser.add_argument("--models",nargs="+",default=["tcn","physics","joint","joint_full"])
    parser.add_argument("--primary",default="joint_full")
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    if args.primary not in args.models:parser.error("Primary must be in models")
    run(args.split,args.models,args.primary,args.limit or (128 if args.split=="extra" else 512))


if __name__=="__main__":
    main()

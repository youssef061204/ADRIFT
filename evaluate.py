"""Locked, paired, archived-fix evaluation. Run from repository root."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import forecast
from search import STRATEGIES, Sensor, detection, ensemble, simulate

OUT=Path("artifacts")
CONFIG=json.loads(Path("protocol.json").read_text())
SEED=CONFIG["seed"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(d):
    def key(i):
        return hashlib.sha256(f"{d['id'][i]}:{d['time'][i]}".encode()).digest()
    chosen={}
    for i in sorted(range(len(d["id"])), key=key):
        chosen.setdefault(int(d["id"][i]),i)
    return list(chosen.values())[:512]


def metrics(samples,truth):
    center=samples.mean(0)
    residual=samples-center
    cov=np.einsum("nti,ntj->tij",residual,residual)/(len(samples)-1)
    offset=truth-center
    dist=np.linalg.norm(offset,axis=1)
    mahal=np.einsum("ti,tij,tj->t",offset,np.linalg.inv(cov+np.eye(2)*1e-7),offset)
    # Disjoint pairs estimate the independent-draw term in the energy score.
    energy=np.linalg.norm(samples-truth,axis=2).mean()-.5*np.linalg.norm(samples[::2]-samples[1::2],axis=2).mean()
    return dict(ade=float(dist.mean()),fde=float(dist[-1]),energy=float(energy),
                coverage=float((mahal<=4.60517).mean()),area=float((np.pi*4.60517*np.sqrt(np.maximum(0,np.linalg.det(cov)))).mean()),
                **{f"h{h}":float(dist[h-1]) for h in (6,12,24)})


def interval(values):
    a=np.asarray(values)
    means=np.random.default_rng(SEED).choice(a,(CONFIG["bootstrap"],len(a))).mean(1)
    low,high=np.quantile(means,[.025,.975])
    return dict(mean=float(a.mean()),low=float(low),high=float(high))


def evaluate(d,i,seen,sensitivity):
    xy=d["xy"][i]
    truth=xy[48:]
    seed=SEED+int(i)
    models={}
    samples={}
    for name in [*forecast.MODELS,"raw"]:
        samples[name]=forecast.predict(xy[:48],d["lat"][i],d["lon"][i],d["time"][i],name,CONFIG["particles"],seed)
        models[name]=metrics(samples[name],truth)
    scores={}
    travel={}
    hours={}
    def run(label,paths,strategy,sensor=Sensor()):
        route=simulate(ensemble(paths,strategy,seed+1),strategy,sensor)
        scores[label]=detection(truth,route,sensor)
        travel[label]=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
        p=sensor.probability(np.sum((route[1:]-truth[24:])**2,axis=1))
        hours[label]=float(1+np.cumprod(1-p)[:-1].sum())

    for strategy in STRATEGIES:
        run(strategy,samples["physics"],strategy)
    for strategy in ("coherent","shuffled"):
        run("damped_"+strategy,samples["damped"],strategy)
    if sensitivity:
        run("raw",samples["raw"],"coherent")
        run("particles128",samples["physics"][:128],"coherent")
        for label,setting in [("speed4",Sensor(speed=4)),("radius4",Sensor(radius=4)),("horizon2",Sensor(horizon=2))]:
            run(label,samples["physics"],"coherent",setting)
    return dict(index=int(i),wmo=int(d["id"][i]),time=int(d["time"][i]),unseen=int(d["id"][i]) not in seen,
               latitude=float(d["lat"][i]),fast=bool(np.linalg.norm(xy[47]-xy[41])>9),
               models=models,scores=scores,travel=travel,hours=hours)


def summarize(rows):
    def paired(group):
        return interval([r["scores"]["coherent"]-r["scores"]["shuffled"] for r in group])
    groups={}
    for label,condition in {
        "unseen":lambda r:r["unseen"], "seen":lambda r:not r["unseen"],
        "high latitude":lambda r:abs(r["latitude"])>=45,"tropics":lambda r:abs(r["latitude"])<23.5,
        "fast":lambda r:r["fast"],"slow":lambda r:not r["fast"]}.items():
        group=[r for r in rows if condition(r)]
        if group:
            groups[label]=dict(count=len(group),delta=paired(group),ade=float(np.mean([r["models"]["physics"]["ade"] for r in group])))
    models=[dict(name=name,**{k:float(np.mean([r["models"][name][k] for r in rows])) for k in values})
            for name,values in rows[0]["models"].items()]
    strategies=[]
    for name in rows[0]["scores"]:
        group=[r for r in rows if name in r["scores"]]
        score=interval([r["scores"][name] for r in group])
        strategies.append(dict(name=name,count=len(group),score=score.pop("mean"),**score,
            km=float(np.mean([r["travel"][name] for r in group])),hours=float(np.mean([r["hours"][name] for r in group])),
            difference=interval([r["scores"][name]-r["scores"]["coherent"] for r in group])))
    return dict(count=len(rows),models=models,strategies=strategies,delta=paired(rows),groups=groups)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with np.load("data/test.npz") as test:
        d=dict(test)
    manifest=json.loads(Path("data/manifest.json").read_text())
    seen=set()
    for name in ("train","val","cal","test"):
        src=Path("data")/(name+".npz")
        if digest(src)!=manifest["splits"][name]["sha256"]:
            raise ValueError("Split changed: "+name)
        if name!="test":
            with np.load(src) as prior:
                seen.update(prior["id"].tolist())
    indices=select(d)
    files=[Path(p) for p in ("protocol.json","search.py","forecast.py","train.py","evaluate.py","data/manifest.json")]
    files.extend(p for p in (OUT/"models").iterdir() if p.suffix in (".pkl",".pt"))
    freeze=dict(indices=indices,hashes={p.as_posix():digest(p) for p in files})
    key=hashlib.sha256(json.dumps(freeze,sort_keys=True).encode()).hexdigest()[:16]
    folder=OUT/"runs"/key
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"freeze.json").write_text(json.dumps(freeze,indent=2))
    rows=[]
    start=time.perf_counter()
    with threadpool_limits(1):
        for j,i in enumerate(indices):
            path=folder/f"{i}.json"
            if not path.exists():
                row=evaluate(d,i,seen,j<128)
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row,allow_nan=False))
                tmp.replace(path)
            rows.append(json.loads(path.read_text()))
            if j%32==0:
                print(j,len(indices),round(time.perf_counter()-start,1),flush=True)
    result=dict(run=key,**summarize(rows))
    payload=json.dumps(result,indent=2,allow_nan=False)
    (folder/"results.json").write_text(payload)
    tmp=OUT/"results.tmp"
    tmp.write_text(payload)
    tmp.replace(OUT/"results.json")
    print(result["delta"])


if __name__=="__main__":
    main()

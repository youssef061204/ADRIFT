"""Training, calibration and validation-only assessment for ADRIFT v2."""
import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from adrift.model import ROOT, MODES, JointNet, prepare, loss, linear_features, sample_encoded


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as f:
        writer(f)
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_split(path, limit, seed, matched):
    with np.load(path) as a:
        d = {k: a[k] for k in a.files}
    idx = np.arange(len(d["xy"]))
    if matched:
        idx = idx[np.asarray(d["wind_mask"]).all(1)]
    if len(idx) > limit:
        idx = np.random.default_rng(seed).choice(idx, limit, replace=False)
    if len(idx) < 20:
        raise ValueError(f"Insufficient eligible windows: {path} ({len(idx)})")
    d = {k: a[idx] for k, a in d.items() if a.ndim and len(a) == len(d["xy"])}
    v, c, w = prepare(d["xy"][:, :48], d["lat"], d["lon"], d["time"],
                       d.get("strain"), d.get("wind"), d.get("wind_mask"))
    y = np.diff(d["xy"][:, 47:], axis=1).reshape(-1, 72)
    return v, c, w, y


def fit_net(name, train, val, args, device, cfg):
    pretrained = torch.load(args.initialize, map_location="cpu", weights_only=True) if args.initialize else None
    scale = float(pretrained["scale"]) if pretrained else float(max(np.sqrt(np.mean(train[0][..., :2] ** 2)), .05))
    training = [torch.from_numpy(x).to(device) for x in train]
    validation = [torch.from_numpy(x).to(device) for x in val]
    log = []
    best = None
    for seed in args.seeds:
        torch.manual_seed(seed)
        net = JointNet(name, scale).to(device)
        if pretrained:
            with torch.no_grad():
                current = net.state_dict()
                for key, value in pretrained["state"].items():
                    if current[key].shape == value.shape:
                        current[key].copy_(value)
                    elif key in ("encoder.0.weight", "head.0.weight"):
                        # New environmental channels start neutral. Preserve
                        # the shared position-only representation exactly.
                        current[key].zero_()
                        current[key][:, :value.shape[1]].copy_(value)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
        progress_path = ROOT / (name + f"_seed{seed}_resume.pt")
        start = 0
        if args.resume and progress_path.exists():
            progress = torch.load(progress_path, map_location="cpu", weights_only=True)
            if progress["config"] != cfg:
                raise ValueError("Training checkpoint config or data hashes changed")
            net.load_state_dict(progress["net"])
            optimizer.load_state_dict(progress["optimizer"])
            torch.set_rng_state(progress["rng"])
            if device == "cuda":
                torch.cuda.set_rng_state_all(progress["cuda_rng"])
            start = progress["epoch"]
            local_best = progress["best"]
            records = progress["records"]
        else:
            local_best = None
            records = []
        for epoch in range(start, args.epochs):
            net.train()
            losses = []
            for i in torch.randperm(len(train[0]), device=device).split(args.batch):
                h, c, w, y = [x[i] for x in training]
                # Random sensor dropout encourages graceful inference when a
                # causal forecast or strain sensor is missing.
                h = h.clone()
                w = w.clone()
                if name in ("joint_strain", "joint_full"):
                    mask = torch.rand(len(h), device=device) < .1
                    h[mask, :, 3:] = 0
                if name in ("joint_wind", "joint_full"):
                    mask = torch.rand(len(h), device=device) < .1
                    w[mask] = 0
                optimizer.zero_grad(set_to_none=True)
                prediction = net(h, c, w)
                value = loss(prediction, y / scale)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
                losses.append(float(value.detach()))
            net.eval()
            with torch.no_grad():
                scores = []
                for h,c,w,y in zip(*(x.split(args.batch) for x in validation)):
                    scores.append((len(h),float(loss(net(h,c,w), y / scale))))
                v = sum(n*x for n,x in scores) / len(val[0])
            record = dict(model=name, seed=seed, epoch=epoch+1, train_loss=float(np.mean(losses)), val_loss=v)
            records.append(record)
            print(json.dumps(record), flush=True)
            if local_best is None or v < local_best["val_loss"]:
                local_best = dict(scale=scale, state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                                  seed=seed, epoch=epoch+1, val_loss=v)
            progress = dict(config=cfg, net=net.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1,
                            best=local_best, records=records, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if device=="cuda" else [])
            atomic(progress_path, lambda f: torch.save(progress,f))
        log.extend(records)
        if best is None or local_best["val_loss"] < best["val_loss"]:
            best=local_best
    atomic(ROOT / (name + ".pt"), lambda f: torch.save(best, f))
    net=JointNet(name,best["scale"])
    net.load_state_dict(best["state"])
    return net.eval(), log


def fit_linear(train):
    h,c,w,y=train
    ridge=Ridge(alpha=50)
    x=linear_features(h,c,w)
    with threadpool_limits(2):
        ridge.fit(x,y)
    residual=y-ridge.predict(x)
    idx=np.random.default_rng(56).choice(len(y),min(4096,len(y)),replace=False)
    result=dict(coef=ridge.coef_.T,intercept=ridge.intercept_,residual=residual[idx]-residual[idx].mean(0))
    atomic(ROOT/"linear_env.npz",lambda f:np.savez_compressed(f,**result))
    return result


def path_scores(paths, truth):
    center = paths.mean(axis=0)
    diff = paths - center
    cov = np.einsum("nhi,nhj->hij",diff,diff)/(len(paths)-1) + np.eye(2)*1e-6
    err = truth-center
    mahal = np.sqrt(np.maximum(0,np.einsum("hi,hij,hj->h",err,np.linalg.inv(cov),err)))
    distance=np.linalg.norm(err,axis=-1)
    variograms = []
    for lag in (1, 6, 12, 24):
        observed = np.sqrt(np.linalg.norm(truth[lag:] - truth[:-lag], axis=-1))
        predicted = np.sqrt(np.linalg.norm(paths[:, lag:] - paths[:, :-lag], axis=-1)).mean(0)
        variograms.append(np.square(observed - predicted).mean())
    return {
        "ade":float(distance.mean()),"fde":float(distance[-1]),
        **{f"error_{i}h":float(distance[i-1]) for i in (6,12,24,36)},
        "energy":float(np.linalg.norm(paths-truth,axis=-1).mean()-.5*np.linalg.norm(paths[::2]-paths[1::2],axis=-1).mean()),
        "path_energy":float(np.linalg.norm((paths-truth).reshape(len(paths),-1),axis=-1).mean()-.5*np.linalg.norm((paths[::2]-paths[1::2]).reshape(len(paths)//2,-1),axis=-1).mean()),
        "variogram":float(np.mean(variograms)),
        **{f"coverage_{p}":float((mahal<=np.sqrt(-2*np.log(1-p/100))).mean()) for p in (50,80,90,95)},
        "area90":float((np.pi*4.605170186*np.sqrt(np.linalg.det(cov))).mean())
    },mahal


def assess(data, name, loaded, calibration=None, perturb=None):
    h,c,w,y=data
    metrics=[]
    mahals=[]
    with threadpool_limits(1),torch.no_grad():
        for i in range(len(y)):
            hist=h[i:i+1].copy(); env=w[i:i+1].copy()
            rng=np.random.default_rng(7291+i)
            if perturb=="missing":
                hist[...,3:]=0;env[:]=0
            if perturb=="noisy":
                hist[..., :2]+=rng.normal(0,.2,hist[...,:2].shape)
            if perturb=="missing_history":
                start = rng.integers(1, 37)
                stop = start + 8
                displacement = hist[0, start:stop, :2].sum(0)
                hist[0, start:stop, :2] = 0
                hist[0, start:stop, 2] = 0
                hist[0, stop, :2] += displacement
            samples=sample_encoded(hist,c[i:i+1],env,name,128,rng,loaded)
            if calibration is not None:
                center=samples.mean(0)
                samples=center+(samples-center)*calibration[None,:,None]
            row,m=path_scores(samples,y[i].reshape(36,2).cumsum(0))
            metrics.append(row);mahals.append(m)
    return {k:float(np.mean([r[k] for r in metrics])) for k in metrics[0]},np.asarray(mahals)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,default=Path("data/v2"))
    parser.add_argument("--models",nargs="+",default=list(MODES)+["linear_env"])
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,123,7291])
    parser.add_argument("--batch",type=int,default=512)
    parser.add_argument("--limit",type=int,default=50000)
    parser.add_argument("--val-limit",type=int,default=2000)
    parser.add_argument("--cal-limit",type=int,default=1000)
    parser.add_argument("--matched",action="store_true")
    parser.add_argument("--initialize", type=Path, help="Shared trajectory-only checkpoint for matched fine tuning")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    cfg=dict(epochs=args.epochs,seeds=args.seeds,batch=args.batch,limit=args.limit,val_limit=args.val_limit,
             cal_limit=args.cal_limit,matched=args.matched,device=device,torch_version=str(torch.__version__),
             hashes={k:sha(args.dataset/(k+".npz")) for k in ("train","val","cal")},
             initialization_sha256=sha(args.initialize) if args.initialize else None)
    train,val,cal=[load_split(args.dataset/(k+".npz"),limit,seed,args.matched)
                   for k,limit,seed in zip(("train","val","cal"),(args.limit,args.val_limit,args.cal_limit),(42,43,44))]
    results_path=ROOT/"metrics.json"
    results=json.loads(results_path.read_text()) if results_path.exists() else {}
    for name in args.models:
        started=time.perf_counter()
        if name=="linear_env":
            loaded=fit_linear(train);records=[]
        else:
            loaded,records=fit_net(name,train,val,args,device,cfg)
        raw,mahal=assess(cal,name,loaded)
        factor=np.maximum(.03,np.quantile(mahal,.9,axis=0)/np.sqrt(4.605170186)).astype(np.float32)
        atomic(ROOT/(name+"_calibration.npz"),lambda f:np.savez(f,scale=factor))
        calibrated,_=assess(cal,name,loaded,factor)
        # Validation split was used to select models, so these measurements
        # are development diagnostics, never final confirmation estimates.
        validation,_=assess(val,name,loaded,factor)
        missing,_=assess(val,name,loaded,factor,"missing")
        noisy,_=assess(val,name,loaded,factor,"noisy")
        missing_history,_=assess(val,name,loaded,factor,"missing_history")
        result=dict(config=cfg,counts=dict(train=len(train[0]),val=len(val[0]),cal=len(cal[0])),records=records,
                    calibration_raw=raw,calibration_fitted=calibrated,validation_diagnostic=validation,
                    validation_missing_env=missing,validation_noisy_velocity=noisy,
                    validation_missing_history=missing_history,elapsed_seconds=time.perf_counter()-started)
        results[name]=result
        atomic(results_path,lambda f:f.write(json.dumps(results,indent=2,allow_nan=False).encode()))
        print(name,validation,flush=True)

if __name__=="__main__":
    main()

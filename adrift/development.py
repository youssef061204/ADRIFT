
"""Predeclared exploratory controls on 2025 observations, never confirmation."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from adrift.evaluation import select,atomic_json,interval
from adrift.model import predict
from adrift.planning import Config,Planner
from adrift.planning_eval import evaluate_case,evaluate_policy

ROOT=Path(__file__).resolve().parent.parent


def main():
    torch.set_num_threads(1)
    with np.load(ROOT/"data/v2/dev.npz") as f:
        data=dict(f)
    covered=np.flatnonzero(data["wind_mask"].all(1))
    sub={k:v[covered] for k,v in data.items()}
    indices=covered[select(sub,16)]
    rows=[]
    times=[]
    with threadpool_limits(1):
        for j,i in enumerate(indices):
            xy=data["xy"][i]
            cloud=predict(xy[:48],data["lat"][i],data["lon"][i],data["time"][i],
                          data["strain"][i],data["wind"][i],data["wind_mask"][i],
                          "joint_full",256,7291+int(i))
            row=evaluate_case(cloud,xy[48:],7291+int(i),factorial=True)
            rows.append(dict(index=int(i),wmo=int(data["id"][i]),results=row))
            print(j+1,len(indices),flush=True)
            if j<8:
                big=predict(xy[:48],data["lat"][i],data["lon"][i],data["time"][i],
                          data["strain"][i],data["wind"][i],data["wind_mask"][i],"joint_full",4096,7291+int(i))
                planner=Planner(big,"no_query")
                for _ in range(12):
                    t=time.perf_counter();action=planner.decide();times.append((time.perf_counter()-t)*1000)
                    planner.apply(action)
    summary={k:dict(score=interval([r["results"][k]["score"] for r in rows]),
                    expected_km=float(np.mean([r["results"][k]["expected_km"] for r in rows])))
             for k in rows[0]["results"]}
    atomic_json(ROOT/"artifacts/v2/development-controls.json",dict(count=len(rows),particles=256,results=summary,rows=rows,
        performance={"scope":"4096-particle no-query planner, eight separate covered development scenarios",
                     "n":len(times),"median_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),"max_ms":float(max(times))}))
    print("Done")

if __name__=="__main__":main()


"""Commands for preparing, training, evaluating and verifying the research."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent


def verify_data():
    manifest=json.loads((ROOT/"artifacts/v2/dataset-manifest.json").read_text())
    for name,record in manifest["splits"].items():
        file=ROOT/"data/v2"/(name+".npz")
        with file.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==record["sha256"],name
        print(name,record["windows"],record["complete_wind"],"verified")


def verify_release():
    catalog=json.loads((ROOT/"web/public/bundles/catalog.json").read_text())
    for item in catalog:
        base=ROOT/"web/public/bundles"
        case=json.loads((base/item["file"]).read_text())
        raw=(base/case["pathsFile"]).read_bytes()
        assert len(raw)==case["particles"]*36*2*4
        assert hashlib.sha256(raw).hexdigest()==case["sha256"]
    print(len(catalog),"case bundles verified")
    subprocess.run(["node","web/scripts/parity.mjs"],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(prog="adrift")
    parser.add_argument("command",choices=("verify-data","verify-baselines","train","evaluate","benchmark","verify-release","prepare","export"))
    args,rest=parser.parse_known_args()
    if args.command=="verify-data":verify_data()
    elif args.command=="verify-release":verify_release()
    elif args.command=="verify-baselines":
        subprocess.run([sys.executable,"-m","pytest","-q","tests/test_search.py","tests/test_forecast.py","tests/test_evaluate.py","tests/test_planning2.py","tests/test_model2.py"],cwd=ROOT,check=True)
    else:
        modules={"train":"training","evaluate":"evaluation","benchmark":"development","prepare":"data","export":"release"}
        subprocess.run([sys.executable,"-m","adrift."+modules[args.command],*rest],cwd=ROOT,check=True)

if __name__=="__main__":main()

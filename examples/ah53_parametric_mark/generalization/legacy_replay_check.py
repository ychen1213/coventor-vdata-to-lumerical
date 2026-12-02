"""Compare previous delivered model generation under the frozen and updated code."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from geometry_matrix import HERE, MODEL_ROOT, modules, save


def fingerprint(stage):
    model,_,_=modules(stage)
    config,coeff=model.load_model(MODEL_ROOT/"scan_model/model.json")
    result={}
    for label,scale in (("baseline",1.),("half_replay",.5)):
        config["silicon"]["ler"]["scale"]=scale
        silicon,film=model.objects(config,coeff,512)
        xy=np.meshgrid(np.linspace(16,32,51),np.linspace(-14,14,59))
        solid=hashlib.sha256()
        for z in np.linspace(.170,.500,53):
            solid.update(silicon.section(z).wkb)
        membrane=hashlib.sha256()
        for h in film.heights(*xy):
            membrane.update(np.ascontiguousarray(h).tobytes())
        result[label]={"silicon_sections_sha256":solid.hexdigest(),"film_xy_sha256":membrane.hexdigest()}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child",choices=("before","after"))
    args=p.parse_args()
    if args.child:
        print(json.dumps(fingerprint(args.child)),flush=True)
        return
    results={stage:json.loads(subprocess.check_output([sys.executable,str(Path(__file__).resolve()),"--child",stage]))
             for stage in ("before","after")}
    output=dict(cases=results, same_hashes=results["before"]==results["after"])
    save(HERE/"legacy_replay_check.json",output)
    print(json.dumps(output,indent=2))
    if not output["same_hashes"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()

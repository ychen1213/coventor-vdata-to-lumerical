"""Read supported Coventor material occupancies without a Coventor runtime."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VDATA_Standalone"))
from vdata_standalone.reader import decode_vdata, inspect_vdata

ALIASES = {
    "silicon":{"sixtal","si","silicon","syntheticsi"},
    "oxide":{"sio2","sio2teos","sio2thermal","silicondioxide","oxide"},
    "nitride":{"si3n4","si3n4lpcvd","siliconnitride","nitride"},
    "air":{"air","void","vacuum"},
}
CANONICAL = {"silicon":"/Silicon/Si_Xtal","oxide":"/Oxides/SiO2_TEOS",
             "nitride":"/Nitrides/Si3N4_LPCVD"}
CACHE_ROOT = Path(os.environ.get("LOCALAPPDATA",tempfile.gettempdir()))/"CoventorStudy/ParametricRoleCache"


def material_role(name):
    token = re.sub(r"[^a-z0-9]","",name.lower().split("/")[-1])
    return next((role for role, names in ALIASES.items() if token in names),None)


def calculate(source, destination, header):
    roles = {row["id"]:material_role(row["name"]) for row in header["materials"]}
    if "silicon" not in roles.values():
        raise ValueError("No supported silicon material was found in the VDATA palette")
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix="decode-") as temp:
        raw, meta = decode_vdata(source,output_path=Path(temp)/"records.npy")
        try:
            unknown = sorted(i for i in meta["material_ids_in_records"] if roles.get(i) is None)
            if unknown:
                names=[r["name"] for r in meta["materials"] if r["id"] in unknown]
                raise ValueError(f"Occupied materials lack an explicit silicon, oxide, nitride or air mapping: {names or unknown}")
            nx,ny,nz=raw.shape[:3]
            pending=destination.with_suffix(f".{os.getpid()}.tmp")
            try:
                with h5py.File(pending,"w") as stream:
                    ds=stream.create_dataset("cumulative",(nz,ny,nx,3),dtype="u1",compression="lzf",
                                             chunks=(1,min(400,ny),min(64,nx),3))
                    used=set(meta["material_ids_in_records"])
                    primary={key:[i for i in used if roles.get(i)==key] for key in CANONICAL}
                    info={key:meta[key] for key in ("origin_m","dimensions_xyz","source_sha256","voxel_size_m")}
                    source_records=[{**r,"role":roles[r["id"]]} for r in meta["materials"]]
                    info["source_materials"]=source_records
                    info["materials"]=[{**r,"name":CANONICAL.get(r["role"],r["name"])} for r in source_records
                                       if r["id"] in used]
                    info["roles"]=sorted({roles[i] for i in used if roles.get(i) is not None})
                    ds.attrs["meta"]=json.dumps(info)
                    for x in range(0,nx,64):
                        record=raw[x:x+64]
                        q,first,second=np.moveaxis(record,-1,0)
                        q=np.minimum(q,128)
                        population=np.zeros_like(q)
                        values=[]
                        for ids in primary.values():
                            if ids:
                                population=population + np.isin(first,ids)*q+np.isin(second,ids)*(128-q)
                            values.append(population)
                        ds[:,:,x:x+len(record),:]=np.stack(values,axis=-1).transpose(2,1,0,3)
                try:
                    if not destination.is_file():
                        os.replace(pending,destination)
                except PermissionError:
                    if not destination.is_file():
                        raise
            finally:
                pending.unlink(missing_ok=True)
        finally:
            raw._mmap.close()


class NativeField:
    def __init__(self,source):
        source=Path(source).resolve()
        meta=inspect_vdata(source)
        CACHE_ROOT.mkdir(parents=True,exist_ok=True)
        cached=CACHE_ROOT/(meta["source_sha256"]+".h5")
        if not cached.is_file():
            calculate(source,cached,meta)
        self.h=h5py.File(cached,"r")
        self.ds=self.h["cumulative"]
        self.meta=json.loads(self.ds.attrs["meta"])
        self.origin=np.array(self.meta["origin_m"])*1e6
        self.pitch=self.meta["voxel_size_m"]*1e6
        self.shape=np.array(self.meta["dimensions_xyz"])
        self.upper=self.origin+self.shape*self.pitch
        self.plane=lru_cache(maxsize=3)(lambda k:self.ds[k])

    def sample(self,z):
        coord=float(np.clip((z-self.origin[2])/self.pitch-.5,0,self.shape[2]-1))
        low=int(coord)
        scale=coord-low
        lower=self.plane(low).astype(np.float32)
        if not scale:
            return lower
        return (1-scale)*lower+scale*self.plane(low+1).astype(np.float32)

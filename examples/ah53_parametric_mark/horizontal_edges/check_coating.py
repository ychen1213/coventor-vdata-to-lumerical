"""Inspect physical material areas and connectivity after simplifying cumulative outlines."""
from pathlib import Path
import sys
import csv
from shapely.geometry import Polygon

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from horizontal_model import open_model,sections
from sections import polygons


def count(g):
    # Ignore numerical slivers smaller than 0.0001 square nanometres.
    keep=[p for p in polygons(g) if p.area>1e-10]
    return len(keep),sum(1 for p in keep for ring in p.interiors if Polygon(ring).area>1e-10)

def run():
    model,profiles=open_model(HERE/"packages/conformal/horizontal.json")
    planes=model["default_planes_um"]
    result=[]
    for lo,hi in zip([model["extent_um"][0],*planes[:-1]],planes):
        z=(lo+hi)/2
        ref=sections(model,profiles,z)
        simp=sections(model,profiles,z,simplify_nm=.5)
        for ch in profiles:
            r=ref[ch] if not ch else ref[ch].difference(ref[ch-1])
            s=simp[ch] if not ch else simp[ch].difference(simp[ch-1])
            a,b=count(r),count(s)
            result.append(dict(z_nm=z*1000,channel=ch,native_components=a[0],model_components=b[0],
                               native_holes=a[1],model_holes=b[1],xor_um2=r.symmetric_difference(s).area,
                               material_area_um2=r.area))
    with (HERE/"coating_check.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    print("topology disagreements:",[r for r in result if (r["native_components"],r["native_holes"])!=(r["model_components"],r["model_holes"])])

if __name__=="__main__":
    run()

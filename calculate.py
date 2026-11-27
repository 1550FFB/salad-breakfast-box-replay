"""Standalone breakfast-box Table 3 replay from a fixed numerical allowlist."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

BASE = "CTb+D0"
AUG = "CTb+Da"
DUAL = "CTb+(D0+Da)"
GROUPS = ("good", "logical_anomalies", "structural_anomalies")
INPUTS = ("validation_features.npz", "test_features.npz", "validation_calibration.npz", "draws.npz")
LEVELS = ("zoom_0.15", "zoom_0.20")
TOL = 1e-6

def need(condition, detail):
    if not condition:
        raise ValueError(detail)

def close(name, actual, archived):
    error = float(np.max(np.abs(np.asarray(actual)-archived)))
    need(error <= TOL, f"{name}: max absolute error {error}")
    return error

def read_inputs(directory):
    manifest = json.loads((directory / "INPUTS.json").read_text(encoding="utf8"))
    expected = manifest["package_file_sha256"]
    need(set(expected)==set(INPUTS), "input manifest keys")
    result = {}
    for name in INPUTS:
        path = directory / name
        content = path.read_bytes()
        need(hashlib.sha256(content).hexdigest()==expected[name], f"{path}: SHA-256 mismatch")
        with np.load(path,allow_pickle=False) as z:
            result[name] = {k:z[k] for k in z.files}
    return [result[name] for name in INPUTS]

def auc_pairs(positive, negative):
    delta = positive[..., :, None] - negative[..., None, :]
    return (delta > 0).astype(float) + .5*(delta == 0)

def bootstrap_samples(matrix, indices):
    frequency = [np.stack([np.bincount(row,minlength=draw.shape[1]) for row in draw]).astype(float)
                 for draw in indices]
    return ((frequency[0] @ matrix) * frequency[1]).sum(1) * (100 / matrix.size)

def export(path, rows):
    with path.open("x",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

def calculate(directory, out):
    v,t,k,d = read_inputs(directory)
    names = v["conditions"].tolist()
    need(len(names)==len(set(names))==23 and np.array_equal(v["conditions"],t["conditions"]), "conditions")
    clean = names.index("clean")
    ids = t["ids"]
    need(np.array_equal(ids,d["ids"]) and len(set(ids))==len(ids)==275, "test/assignment ID order")
    need(len(set(v["ids"]))==len(v["ids"])==62, "validation IDs")
    need(all(x.startswith("breakfast_box/validation/good/") for x in v["ids"]), "validation population")
    need(all(x.startswith("breakfast_box/test/") for x in ids), "test category/split")
    groups = np.array([x.split("/")[2] for x in ids])
    need(tuple(int((groups==g).sum()) for g in GROUPS)==(102,83,90), "test denominators")
    comp_columns = v["composition_columns"].tolist()
    region_columns = v["region_ct"].tolist()
    need(t["composition_columns"].tolist()==comp_columns and t["region_ct"].tolist()==region_columns,
         "split column names")
    i_base,i_aug = comp_columns.index(BASE),comp_columns.index(AUG)
    i_region = region_columns.index("CTb")
    # Verify that the saved calibration came from the full clean validation features.
    raw = {field:v[field][:,clean] for field in ("composition","appearance","region")}
    errors = []
    for key,field in (("comp","composition"),("app","appearance"),("region","region")):
        for suffix,fn in (("mu",np.mean),("std",np.std)):
            metric = f"{key}_{suffix}"
            errors.append(dict(metric=metric,abs_error=close(metric,fn(raw[field],axis=0),k[metric])))
    ref = (raw["composition"]-k["comp_mu"])/k["comp_std"]
    u = ref[:,[i_base,i_aug]].mean(axis=1)
    for metric,actual in (("u_mu",u.mean()),("u_std",u.std()),
                          ("rho",np.corrcoef(ref[:,[i_base,i_aug]].T)[0,1])):
        errors.append(dict(metric=metric,abs_error=close(metric,actual,k[metric])))

    def decode(data):
        comp = (data["composition"]-k["comp_mu"])/k["comp_std"]
        dual = (comp[:,:,[i_base,i_aug]].mean(axis=2)-k["u_mu"])/k["u_std"]
        composition = np.stack((comp[:,:,i_base],dual),axis=2)
        app = (data["appearance"]-k["app_mu"])/k["app_std"]
        sd = k["region_std"][i_region]
        zr = (data["region"][:,:,i_region]-k["region_mu"][i_region])/np.where(sd>0,sd,1)*(sd>0)
        reg = zr[:,:,0]+zr[:,:,1:].sum(axis=2)/6
        return dict(composition=composition,fused=composition+app[:,:,None]+reg[:,:,None])
    scores = decode(t)
    systems = (BASE,DUAL)
    threshold = decode(v)["fused"][:,clean].max(axis=0)
    thresholds = k["threshold"][[k["systems"].tolist().index(s) for s in systems]]
    for i,system in enumerate(systems):
        errors.append(dict(metric=f"threshold:{system}",actual=threshold[i],archived=thresholds[i],
                           abs_error=close(system,threshold[i],thresholds[i])))
    picks = d["half"]
    need(picks.shape==(100,275) and set(np.unique(picks))=={0,1}, "half assignment shape or values")
    normal,logical = groups==GROUPS[0],groups==GROUPS[1]
    indices = [d["bootstrap_"+g] for g in (GROUPS[1],GROUPS[0])]
    for a,n in zip(indices,(83,102)):
        need(a.shape==(2000,n) and a.dtype.kind in "iu" and a.min()>=0 and a.max()<n,
             f"bootstrap index range/shape: {n}")
    counts,branches,paired,draws = [],[],[],[]
    for si,system in enumerate(systems):
        for j,name in enumerate(names):
            alarms = scores["fused"][:,j,si] > threshold[si]
            row = dict(system=system,condition=name,threshold=threshold[si])
            for group in GROUPS:
                selected = groups==group
                row[group+"_above"] = int(alarms[selected].sum())
                row[group+"_n"] = int(selected.sum())
            row["logical_missed"] = row[GROUPS[1]+"_n"]-row[GROUPS[1]+"_above"]
            counts.append(row)
    gain_samples = {}
    for branch,values in scores.items():
        matrices = {}
        for si,system in enumerate(systems):
            vclean = values[:,clean,si]
            for j,name in enumerate(names):
                changed = values[:,j,si]
                mixed = np.where(picks,changed,vclean)
                pairs = auc_pairs(mixed[:,logical],mixed[:,normal])
                half = pairs.mean(axis=(1,2))*100
                if name in LEVELS:
                    draws.extend(dict(branch=branch,system=system,condition=name,draw=i,auroc_pct=x)
                                 for i,x in enumerate(half))
                same = auc_pairs(changed[logical],changed[normal]).mean()*100
                branches.append(dict(system=system,branch=branch,condition=name,same=same,half=half.mean(),
                    normal_only=auc_pairs(vclean[logical],changed[normal]).mean()*100,
                    abnormal_only=auc_pairs(changed[logical],vclean[normal]).mean()*100))
                if name in ("clean",*LEVELS):
                    matrices[si,name] = pairs.mean(axis=0)
        for measure,conditions in (("clean",("clean",)),("G",LEVELS)):
            a,b = (np.mean([matrices[si,name] for name in conditions],axis=0) for si in range(2))
            delta = b-a
            samples = bootstrap_samples(delta, indices)
            lo,hi = np.percentile(samples, [2.5, 97.5])
            if measure == "G":
                gain_samples[branch] = samples
            paired.append(dict(branch=branch,measure=measure,baseline=a.mean()*100,ensemble=b.mean()*100,
                               delta=delta.mean()*100,low=lo,high=hi))
    pk = {(r["branch"],r["measure"]):r for r in paired}
    c,f,clean_f = pk["composition","G"],pk["fused","G"],pk["fused","clean"]
    need(np.all(gain_samples["composition"] > 0), "positive composition gains in all paired draws")
    retention_low, retention_high = np.percentile(
        100 * gain_samples["fused"] / gain_samples["composition"], [2.5, 97.5]
    )
    retention = dict(composition_base=c["baseline"],composition_ensemble=c["ensemble"],
        fused_base=f["baseline"],fused_ensemble=f["ensemble"],delta_comp=c["delta"],delta_fused=f["delta"],
        retention_pct=100*f["delta"]/c["delta"],low_G=f["low"],high_G=f["high"],
        delta_clean=clean_f["delta"],low_clean=clean_f["low"],high_clean=clean_f["high"],
        pass_direction=(f["delta"]>0 and clean_f["delta"]>=-1),
        low_composition_G=c["low"], high_composition_G=c["high"],
        low_retention_pct=retention_low, high_retention_pct=retention_high)
    out.mkdir(exist_ok=False,parents=True)
    for name,data in (("alarm_counts",counts),("branches",branches),("paired",paired),("draw_auroc",draws),
                      ("calibration_checks",errors),("retention",[retention])):
        export(out/(name+".csv"),data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=Path("inputs"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    arg=parser.parse_args()
    try:
        calculate(arg.inputs,arg.out)
    except (OSError, ValueError,KeyError) as exc:
        sys.exit(str(exc))


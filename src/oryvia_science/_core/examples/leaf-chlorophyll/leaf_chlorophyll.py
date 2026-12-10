"""Nondestructive prediction of total leaf chlorophyll (µg/cm²) from four reflectance bands."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

BANDS = ("G", "R", "RE", "N")
MODELS = ("NDRE", "CIre", "OLS3", "ridge3")
SCHEMA = "oryvia.leaf_chlorophyll.adaptive.v1"
CANDIDATES = [name + ("_bounded" if bounded else "") for name in MODELS for bounded in (False, True)]


def read_table(path, fields):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)) or not set(fields) <= set(reader.fieldnames):
            raise ValueError("Missing or repeated TSV column")
        rows = list(reader)
    if not rows or len({r["id"] for r in rows}) != len(rows) or any(None in r or not r["id"].strip() for r in rows):
        raise ValueError("Each optical measurement requires a unique nonempty ID and a complete TSV row")
    return rows


def features(rows):
    x = np.array([[float(r[key]) for key in BANDS] for r in rows])
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Expected finite leaf reflectance fractions from 0 to 1")
    g, red, re, n = x.T
    if np.any(re == 0) or np.any(g+n == 0) or np.any(red+n == 0):
        raise ValueError("Undefined spectral index denominator")
    ndre = (n - re) / (n + re)
    multi = np.column_stack(((n-red)/(n+red), ndre, (n-g)/(n+g)))
    return {"NDRE": ndre[:, None], "CIre": (n/re-1)[:, None], "OLS3": multi, "ridge3": multi}


def predict_one(model, x, bounded):
    lo, hi = np.array(model["low"]), np.array(model["high"])
    outside = ((x < lo) | (x > hi)).sum(axis=1)
    value = np.clip(x, lo, hi) if bounded else x
    pred = model["mean"] + ((value - np.array(model["center"])) / model["scale"]) @ model["coef"]
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")
    return pred, outside


def predict(rows, model):
    if model.get("schema") != SCHEMA or model.get("selected") not in CANDIDATES or model.get("unit") != "ug/cm2":
        raise ValueError("Unrecognized optical model")
    f = features(rows)
    out = {"mean": np.repeat(model["mean"], len(rows))}
    outside = {}
    for candidate in CANDIDATES:
        name = candidate.split("_")[0]
        out[candidate], outside[candidate] = predict_one(model["fits"][name], f[name], candidate.endswith("_bounded"))
    selected = model["selected"]
    out["selected"] = out[selected]
    out["outside_selected"] = outside[selected]
    return out


from dataclasses import dataclass

COL = {"NDRE": [1], "CIre": [3], "OLS3": [0, 1, 2], "ridge3": [0, 1, 2]}


@dataclass
class Summary:
    anchor: np.ndarray
    R: np.ndarray


def join(parts):
    """Combine weighted QR factors expressed relative to different origins."""
    anchor = parts[0][0].anchor
    blocks = []
    for part, scale in parts:
        factor = part.R.copy()
        factor[:, 1:] += factor[:, :1] * (part.anchor-anchor)
        blocks.append(factor * scale)
    return Summary(anchor, np.linalg.qr(np.concatenate(blocks), mode="r"))


def cell_summary(values):
    """The reduced design has unit total weight for this site × species cell."""
    n = len(values)
    anchor = values[0].copy()
    blocks = []
    for start in range(0, n, 8192):
        x = values[start:start+8192]
        design = np.empty((len(x), values.shape[1]+1))
        design[:, 0] = 1.
        design[:, 1:] = x-anchor
        blocks.append(np.linalg.qr(design, mode="r"))
    return Summary(anchor, np.linalg.qr(np.concatenate(blocks), mode="r") / np.sqrt(n))


def fits_from_summary(summary, count, low, high):
    t = summary.R[:, 0]
    norm = t @ t
    offsets = t @ summary.R[:, 1:] / norm
    avg = summary.anchor + offsets
    centered = (summary.R[:, 1:] - t[:, None] * offsets) / np.sqrt(norm)
    fits = {}
    for name, use in COL.items():
        cols = np.asarray(use)
        scale = np.linalg.norm(centered[:, cols], axis=0)
        scale[scale < 1e-12] = 1.
        z = centered[:, cols] / scale
        y = centered[:, -1]
        if name == "ridge3":
            coef = np.linalg.solve(z.T@z + .1*np.eye(len(cols)), z.T@y)
        else:
            # The reference least-squares tolerance counts original rows, not the rows of R.
            rcond = max(count, len(cols)) * np.finfo(float).eps
            coef = np.linalg.lstsq(z, y, rcond=rcond)[0]
        fits[name] = dict(center=avg[cols].tolist(), scale=scale.tolist(), coef=coef.tolist(),
                          mean=float(avg[-1]), low=low[cols].tolist(), high=high[cols].tolist())
    return fits


def choose(losses):
    risk = {k: np.asarray(v) for k,v in losses.items()}
    def paired(d):
        return dict(mean=float(d.mean()), se=float(d.std(ddof=1)/np.sqrt(len(d))))
    gate = {c: paired(risk[c]-risk[c+"_bounded"]) for c in MODELS}
    # Treat differences at the precision of the losses as numeric ties.
    tolerance = 64 * np.finfo(float).eps * max(1., max(abs(np.mean(v)) for v in risk.values()))
    valid = [c for c in CANDIDATES if not c.endswith("_bounded") or gate[c[:-8]]["mean"] > gate[c[:-8]]["se"] + tolerance]
    minimum = min(risk[c].mean() for c in valid)
    best = next(c for c in valid if risk[c].mean() <= minimum + tolerance)
    distances = {c: paired(v-risk[best]) for c,v in risk.items()}
    selected = next(c for c in valid if distances[c]["mean"] <= distances[c]["se"] + tolerance)
    return dict(numeric_tie_tolerance=float(tolerance),eligibility=valid,selected=selected,least_risk=best,paired_range_gain=gate,paired_risk_excess=distances)


def fit_grouped(bands, y, sites, species):
    """Rows must be independent assay units. Inputs are columns G,R,RE,N."""
    bands = np.asarray(bands,dtype=float)
    y = np.asarray(y,dtype=float)
    sites = np.asarray(sites)
    species = np.asarray(species)
    n = len(y)
    if bands.shape != (n,4) or sites.shape != (n,) or species.shape != (n,) or not n:
        raise ValueError("Incompatible or empty row axes")
    if not np.isfinite(bands).all() or not np.isfinite(y).all() or np.any(bands<0) or np.any(bands>1):
        raise ValueError("Invalid source measurement")
    g,r,re,nir=bands.T
    if np.any(re==0) or np.any(g+nir==0) or np.any(r+nir==0):
        raise ValueError("Undefined spectral index")
    species_names, grp = np.unique(species,return_inverse=True)
    site_names, site = np.unique(sites,return_inverse=True)
    if len(species_names)<3:raise ValueError("Need three source species")
    order = np.lexsort((site,grp))
    values = np.empty((n,5))
    for j,vec in enumerate(((nir-r)/(nir+r),(nir-re)/(nir+re),(nir-g)/(nir+g),nir/re-1,y)):
        values[:,j]=vec[order]
    if not np.isfinite(values).all():raise ValueError("Nonfinite spectral index")
    gs, ts=grp[order],site[order]
    bounds=np.r_[0, np.flatnonzero((np.diff(gs)!=0)|(np.diff(ts)!=0))+1,n]
    by_site=[[] for _ in site_names]
    by_group=[[] for _ in species_names]
    k=len(species_names)
    lo=np.full((k,4),np.inf); hi=np.full((k,4),-np.inf)
    for i,j in zip(bounds[:-1],bounds[1:]):
        s,h=ts[i],gs[i]
        v=values[i:j]
        by_site[s].append((h,cell_summary(v)))
        by_group[h].append((i,j))
        lo[h]=np.minimum(lo[h],v[:,:4].min(axis=0))
        hi[h]=np.maximum(hi[h],v[:,:4].max(axis=0))
    full=[]; excluding=[]
    for cells in by_site:
        m=len(cells)
        prefix=[None]*(m+1); suffix=[None]*(m+1)
        for i,(_,cur) in enumerate(cells):
            prefix[i+1]=cur if i==0 else join([(prefix[i],1.),(cur,1.)])
        for i in range(m-1,-1,-1):
            cur=cells[i][1]
            suffix[i]=cur if i==m-1 else join([(cur,1.),(suffix[i+1],1.)])
        full.append((prefix[-1],1/np.sqrt(m)))
        skip={}
        for i,(h,_) in enumerate(cells):
            other=[(v,1.) for v in [prefix[i],suffix[i+1]] if v is not None]
            skip[h]=(join(other) if len(other)>1 else other[0][0],1/np.sqrt(m-1)) if other else None
        excluding.append(skip)
    def balanced(select):
        v=[i for i in select if i is not None]
        return join([(s,w/np.sqrt(len(v))) for s,w in v])
    los=np.vstack([np.full(4,np.inf),np.minimum.accumulate(lo,axis=0)])
    ros=np.vstack([np.minimum.accumulate(lo[::-1],axis=0)[::-1],np.full(4,np.inf)])
    his=np.vstack([np.full(4,-np.inf),np.maximum.accumulate(hi,axis=0)])
    ris=np.vstack([np.maximum.accumulate(hi[::-1],axis=0)[::-1],np.full(4,-np.inf)])
    losses={c:[] for c in CANDIDATES}
    for h,cells in enumerate(by_group):
        summary=balanced([e.get(h,f) for f,e in zip(full,excluding)])
        fits=fits_from_summary(summary,n-sum(j-i for i,j in cells),np.minimum(los[h],ros[h+1]),np.maximum(his[h],ris[h+1]))
        risk={c:0. for c in CANDIDATES}
        for i,j in cells:
            x=values[i:j]
            for name,cols in COL.items():
                for clip in (False,True):
                    pred,_=predict_one(fits[name],x[:,cols],clip)
                    risk[name+("_bounded" if clip else "")] += float(np.mean((pred-x[:,-1])**2))/len(cells)
        for c in risk: losses[c].append(risk[c])
    final=fits_from_summary(balanced(full),n,los[-1],his[-1])
    return dict(schema=SCHEMA,unit="ug/cm2",bands=list(BANDS),
                training_sites=site_names.tolist(),held_species=species_names.tolist(),
                mean=final["NDRE"]["mean"],fits=final,group_losses=losses,**choose(losses))


GEOMETRIES = ("free-leaf", "white-backed", "other")


def geometry_name(value):
    if value not in GEOMETRIES:
        raise ValueError("Declare the leaf measurement geometry: free-leaf, white-backed or other")
    return value


def validate_rows(rows, fields):
    if not rows:
        raise ValueError("Empty measurement table")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not set(fields) <= row.keys() or None in row:
            raise ValueError("Incomplete measurement record")
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError("Measurement IDs must be unique nonempty strings")
        seen.add(identifier)


def train_records(rows, geometry, selection="adaptive"):
    geometry = geometry_name(geometry)
    validate_rows(rows, ["id", "study", "species", "observed", *BANDS])
    studies = [r["study"].strip() for r in rows]
    species = [r["species"].strip().casefold() for r in rows]
    if not all(studies) or not all(species):
        raise ValueError("Every training row needs its source study and species")
    y = np.asarray([float(r["observed"]) for r in rows])
    if np.any(y < 0) or not np.isfinite(y).all():
        raise ValueError("Leaf chlorophyll measurements must be finite and nonnegative in ug/cm2")
    if selection == "fixed-NDRE":
        if len(rows) < 3:
            raise ValueError("Fixed calibration requires at least three measurements")
        x = features(rows)["NDRE"][:, 0]
        study_array, species_array = np.array(studies), np.array(species)
        weights = np.empty(len(rows))
        distinct = np.unique(study_array)
        for study in distinct:
            take = study_array == study
            names, idx, counts = np.unique(species_array[take], return_inverse=True, return_counts=True)
            weights[take] = 1.0 / (len(distinct) * len(names) * counts[idx])
        center, mean = float(weights @ x), float(weights @ y)
        variance = float(weights @ ((x-center)**2))
        if np.sqrt(variance) <= 1e-12:
            raise ValueError("Calibration needs distinct red-edge index values")
        slope = float(weights @ ((x-center)*(y-mean)) / variance)
        pars = dict(low=[float(x.min())], high=[float(x.max())], center=[center],
                    scale=[1.0], mean=mean, coef=[slope])
        return dict(schema=SCHEMA, geometry=geometry, unit="ug/cm2", mean=mean,
                    bands=list(BANDS), selected="NDRE", selection="fixed-NDRE",
                    fits={"NDRE":pars}, training_count=len(rows),
                    training_sites=distinct.tolist(), species=sorted(set(species)))
    if selection != "adaptive":
        raise ValueError("Select adaptive or fixed-NDRE")
    result = fit_grouped([[float(r[key]) for key in BANDS] for r in rows], y, studies, species)
    result["geometry"] = geometry
    result["implementation"] = "grouped_qr_v1"
    return result


def predict_records(rows, model, geometry, exploratory=False):
    geometry = geometry_name(geometry)
    validate_rows(rows, ["id", *BANDS])
    match = geometry_name(model.get("geometry")) == geometry and geometry != "other"
    if not match and not exploratory:
        raise ValueError("Measurement geometry differs or is unspecified. Supply matched calibration or explicitly request exploratory estimates.")
    if model.get("selection") == "fixed-NDRE":
        if model.get("schema") != SCHEMA or model.get("unit") != "ug/cm2" or model.get("selected") != "NDRE":
            raise ValueError("Unrecognized fixed calibration")
        p, outside = predict_one(model["fits"]["NDRE"], features(rows)["NDRE"], False)
        values = {"mean":np.repeat(model["mean"],len(rows)), "NDRE":p, "selected":p, "outside_selected":outside}
    else:
        values = predict(rows, model)
    return [dict(id=row["id"], **{k: (int(v[i]) if k == "outside_selected" else float(v[i]))
                                 for k, v in values.items()}, unit=model["unit"],
                 geometry=geometry, geometry_status="matched" if match else "exploratory")
            for i, row in enumerate(rows)]


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("train", "predict"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--input", type=Path, required=True, help="UTF-8 TSV, optionally gzip-compressed")
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--geometry", choices=GEOMETRIES, required=True)
        if action == "train":
            cmd.add_argument("--selection", choices=("adaptive", "fixed-NDRE"), default="adaptive")
        if action == "predict":
            cmd.add_argument("--model", type=Path, required=True)
            cmd.add_argument("--exploratory", action="store_true", help="Explicitly allow measurements of unmatched or unknown geometry")
    args = parser.parse_args(argv)
    if args.command == "train":
        rows = read_table(args.input, ["id","study","species","observed",*BANDS])
        model = train_records(rows, args.geometry, args.selection)
        data = json.dumps(model, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf8") as file:
            file.write(data)
    else:
        rows = read_table(args.input, ["id", *BANDS])
        records = predict_records(rows, json.loads(args.model.read_bytes()), args.geometry, args.exploratory)
        with args.output.open("x", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, records[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    return 0


def _native_entry():
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError, np.linalg.LinAlgError) as err:
        raise SystemExit(str(err))

"""Classical diagnostics and error decomposition for a positive NFIP payment sample.

No quantum backend calls. The legacy risk_qae package imports Qiskit even for
classical modules, so install its quantum extras; no circuit is executed here.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import warnings

import numpy as np
from scipy.stats import skew, kurtosis

from risk_qae.config import BoundsConfig, DiscretizationConfig
from risk_qae.discretization.histogram import HistogramDiscretizer
from risk_qae.metrics.classical import classical_mean, classical_var_upper_edge as classical_var, classical_tvar_upper_edge_tail as classical_tvar, classical_tvar_index_tail

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = ("0.95", "0.99")
QUBITS = (6, 8, 10)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def git_provenance(root: Path) -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve():
            raise ValueError("not checkout root")
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--untracked-files=normal"))}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def empirical_metrics(samples, alpha: str) -> dict:
    """Inverse empirical CDF and integrated quantile ES with fractional atom."""
    x = np.sort(np.asarray(samples, dtype=np.float64))
    n = x.size
    if n == 0 or x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("nonempty one-dimensional finite sample required")
    a = Fraction(alpha)
    if not 0 < a < 1:
        raise ValueError("alpha must be in (0,1)")
    mass = n*(1-a)
    rank = (n*a.numerator + a.denominator - 1)//a.denominator
    q = float(x[rank-1])
    whole = mass.numerator//mass.denominator
    frac = float(mass-whole)
    numerator = float(x[n-whole:].sum(dtype=np.float64)) if whole else 0.0
    if frac:
        numerator += frac*float(x[n-whole-1])
    return {"var": q, "tvar": numerator/float(mass),
            "n_gt_var": int(n-np.searchsorted(x,q,side="right")),
            "n_ge_var": int(n-np.searchsorted(x,q,side="left")),
            "n_eq_var": int(np.searchsorted(x,q,side="right")-np.searchsorted(x,q,side="left")),
            "target_tail_mass_observations": float(mass)}


def weighted_metrics(values, counts, alpha: str) -> dict:
    """Exact integer-count quantile and integrated expected shortfall on bins."""
    a = Fraction(alpha)
    counts = np.asarray(counts, dtype=np.int64)
    values = np.asarray(values,dtype=float)
    n = int(counts.sum())
    rank = (n*a.numerator+a.denominator-1)//a.denominator
    idx = int(np.searchsorted(np.cumsum(counts),rank,side="left"))
    mass = Fraction(n)*(1-a)
    cumulative_above = np.cumsum(counts[::-1])[::-1]-counts
    used = np.maximum(0,np.minimum(counts.astype(float),float(mass)-cumulative_above))
    return {"var": float(values[idx]), "tvar": float(np.dot(used,values)/float(mass)),
            "var_bin_index": idx}


def stats(x):
    n = x.size
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s, k = float(skew(x, bias=True)), float(kurtosis(x, fisher=True, bias=True))
    return {"n": int(n), "min": float(x.min()), "max": float(x.max()),
            "mean": float(x.mean()), "variance_population": float(x.var()),
            "std_population": float(x.std()), "median": float(np.median(x)),
            "quantile_25_linear": float(np.quantile(x,.25)), "quantile_75_linear": float(np.quantile(x,.75)),
            "skewness_population": s if np.isfinite(s) else None,
            "kurtosis_excess_population": k if np.isfinite(k) else None,
            "kurtosis_pearson_population": k+3 if np.isfinite(k) else None,
            "tail": {a: empirical_metrics(x,a) for a in ALPHAS}}


def compare_discretization(x, raw):
    """Compare raw -> winsorized -> midpoint PMF -> legacy paper oracle."""
    results=[]
    for label, bounds in (("repository_default", (0.1,99.9)), ("full_range_sensitivity", (0.,100.))):
        bcfg = BoundsConfig(clip_percentiles=bounds)
        lo, hi = np.percentile(x,bounds)
        if hi <= lo:
            raise ValueError("constant sample/bounds; cannot benchmark bins meaningfully")
        clipped = np.clip(x,lo,hi)
        w = stats(clipped)
        for n in QUBITS:
            d = HistogramDiscretizer().fit({"samples":x}, DiscretizationConfig(n_index_qubits=n),bcfg)
            counts=np.histogram(clipped,bins=d.bin_edges)[0]
            assert counts.sum()==x.size and np.allclose(d.pmf,counts/x.size,rtol=0,atol=1e-15)
            mean_disc=classical_mean(d).mean
            row={"bounds_policy":label,"qubits":n,"bins":2**n,"lower":float(lo),"upper":float(hi),
                 "bin_width":float(d.bin_edges[1]-d.bin_edges[0]),
                 "clipped_below":int(np.count_nonzero(x<lo)),"clipped_above":int(np.count_nonzero(x>hi)),
                 "mean":{"raw":raw["mean"],"winsorized":w["mean"],"midpoint":mean_disc},
                 "tail":{}}
            for a in ALPHAS:
                midpoint=weighted_metrics(d.bin_values,counts,a)
                lvar=classical_var(d,float(a))
                ltv=classical_tvar(d,float(a))
                itv=classical_tvar_index_tail(d,float(a))
                row["tail"][a]={"raw":raw["tail"][a],"winsorized":w["tail"][a],"midpoint":midpoint,
                                "legacy_var_upper_edge":lvar.var,"legacy_var_bin_index":lvar.var_bin_index,
                                "legacy_tvar_excluding_crossing_bin":ltv.tvar,"legacy_tail_prob":ltv.tail_prob,
                                "index_tail_mean_including_crossing_bin":itv.tvar,"index_tail_prob":itv.tail_prob,
                                "legacy_empty_tail_fallback":bool(ltv.tail_prob<=0),
                                "float_cdf_index_disagrees_with_integer_oracle":bool(lvar.var_bin_index!=midpoint["var_bin_index"])}
            results.append(row)
    return results


def flat_errors(rows):
    for row in rows:
        common={k:row[k] for k in ("bounds_policy","qubits","bins","lower","upper","bin_width","clipped_below","clipped_above")}
        for metric,alpha,raw,clip,mid,legacy,index in [
            ("mean","",row["mean"]["raw"],row["mean"]["winsorized"],row["mean"]["midpoint"],row["mean"]["midpoint"],None),
            *[(name,a,v["raw"][name],v["winsorized"][name],v["midpoint"][name],
               v["legacy_var_upper_edge"] if name=="var" else v["legacy_tvar_excluding_crossing_bin"],
               v["index_tail_mean_including_crossing_bin"] if name=="tvar" else None)
              for a,v in row["tail"].items() for name in ("var","tvar")]]:
            yield {**common,"metric":metric,"alpha":alpha,"raw":raw,"winsorized":clip,"midpoint":mid,
                   "legacy":legacy,"index_tail_mean":index,
                   "clipping_error":clip-raw,"binning_error":mid-clip,"legacy_convention_error":legacy-mid,
                   "legacy_minus_raw":legacy-raw,"legacy_relative_error":(legacy-raw)/raw if raw else None}


def figures(x,rows,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    axes[0,0].hist(x,bins=100,color="#356c95")
    axes[0,0].set(title="Linear histogram",xlabel="Building payment (USD)",ylabel="Claim records")
    bins=np.geomspace(float(x.min()),float(x.max()),101)
    axes[0,1].hist(x,bins=bins,color="#356c95")
    axes[0,1].set(xscale="log",yscale="log",title="Log-bin histogram",xlabel="Building payment (USD)",ylabel="Claim records")
    vals,counts=np.unique(x,return_counts=True)
    cdf=np.cumsum(counts)/x.size
    # Full tie-aware curve; downsample only for rendering, never calculation.
    sel=np.unique(np.r_[np.linspace(0,vals.size-1,min(10000,vals.size),dtype=int),np.flatnonzero(cdf>=.95)[::max(1,np.count_nonzero(cdf>=.95)//2000)]])
    axes[1,0].step(vals[sel],cdf[sel],where="post",color="#356c95")
    axes[1,0].set(title="Empirical CDF",xlabel="Building payment (USD)",ylabel="P(X ≤ x)",ylim=(0,1.01))
    tail=(x.size-np.cumsum(counts))/x.size
    keep=sel[tail[sel]>0]
    axes[1,1].step(vals[keep],tail[keep],where="post",color="#356c95")
    axes[1,1].set(xscale="log",yscale="log",title="Empirical CCDF (strict)",xlabel="Building payment (USD)",ylabel="P(X > x)")
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.suptitle("NFIP positive building payments (nominal USD)")
    for ext in ("png","pdf"):
        fig.savefig(output/f"fema_diagnostics.{ext}",dpi=180)
    plt.close(fig)
    flat=list(flat_errors(rows))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,label in zip(axes,("repository_default","full_range_sensitivity"),strict=True):
        for metric,alpha in (("mean",""),("var","0.95"),("tvar","0.95"),("var","0.99"),("tvar","0.99")):
            sub=[r for r in flat if r["bounds_policy"]==label and r["metric"]==metric and r["alpha"]==alpha]
            ax.plot([r["qubits"] for r in sub],[100*(r["midpoint"]-r["raw"])/r["raw"] for r in sub],
                    "o-",label=f"{metric.upper()} {alpha}".strip())
        ax.axhline(0,color="black",lw=.7)
        ax.set(xticks=QUBITS,xlabel="Index qubits",ylabel="Midpoint oracle − raw (%)",
               title="Default 0.1–99.9% clipping" if label=="repository_default" else "Full-range sensitivity")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(output/f"discretization_error.{ext}",dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--source-manifest",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    provenance=git_provenance(ROOT)
    source=json.loads(args.source_manifest.read_text())
    data_sha=sha256_file(args.data)
    # The data artifact must agree with the acquisition/preprocessing manifest.
    expected=source["outputs"]["fema_building_positive.npy"]["sha256"]
    if expected != data_sha:
        raise ValueError("benchmark checksum disagrees with source manifest")
    x=np.load(args.data,allow_pickle=False)
    if x.ndim!=1 or x.size<2 or not np.all(np.isfinite(x)&(x>0)):
        raise ValueError("benchmark must contain only finite positive 1D samples")
    if int(source["retained_positive_building"]) != x.size:
        raise ValueError("benchmark count disagrees with source manifest")
    raw=stats(x)
    rows=compare_discretization(x,raw)
    args.output.mkdir(parents=True,exist_ok=False)
    manifest={**provenance,"data_sha256":data_sha,
              "acquisition_manifest_sha256":sha256_file(args.source_manifest),
              "dataset":args.data.name,"n":int(x.size),"alphas":list(ALPHAS),"index_qubits":list(QUBITS),
              "seed":None,"randomness":"none; full empirical sample",
              "python":platform.python_version(),"packages":{n:version(n) for n in ("numpy","scipy","matplotlib")},
              "source_code_sha256":sha256_file(Path(__file__)),
              "quantum_executed":False}
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    (args.output/"classical_metrics.json").write_text(json.dumps({"raw":raw,"discretization":rows},indent=2,allow_nan=False)+"\n")
    flat=list(flat_errors(rows))
    with (args.output/"discretization_errors.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader();writer.writerows(flat)
    figures(x,rows,args.output)
    print(json.dumps(raw,indent=2))


if __name__=="__main__":
    main()

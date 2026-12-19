"""Shared loading for the physics probes. Paths: the repository is found from this file; every cache goes to ../work (not versioned)."""
import sys, os, pickle, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; REPO = ROOT.parents[1]; WORK = ROOT/"work"; WORK.mkdir(exist_ok=True); W = str(WORK)+"/"
if not (WORK/"data").exists(): (WORK/"data").symlink_to(REPO/"data")
sys.path[:0] = [str(REPO), str(REPO/"src")]
os.chdir(WORK)
import numpy as np, pandas as pd
CACHE = WORK/"pop.pkl"
def load():
    if CACHE.exists():
        return pickle.load(open(CACHE,"rb"))
    from src.cores.common import parent_catalogue
    from src.cores import registry as R, analysis as A
    pc = parent_catalogue(); reg = R.load_registry(); P = A.Populations(pc, reg)
    ix = pd.read_csv(REPO/"data/galspecindx_dr12.csv", dtype={"specobjid":"int64"}).set_index("specobjid")
    d = dict(pc=pc, reg=reg, cg=P.cg, cores=P.cores, broad=P.broad, rg=P.rg, pool=P.pool, targets=P.targets,
             core_configs=P.core_configs, capped=P.capped, prefixes=P.prefixes, caps=P.caps, cg_iso=P.cg_iso, cg_other=P.cg_other)
    for k in ("pc","cg","cores","broad","rg","pool"):
        s = ix.lick_hd_a.where((ix.lick_hd_a>-9000)&(ix.lick_hd_a_err>0))
        d[k]["hda"] = pd.to_numeric(d[k].specobjid.map(s))
        d[k]["hda_err"] = pd.to_numeric(d[k].specobjid.map(ix.lick_hd_a_err))
        d[k]["dn_err"] = pd.to_numeric(d[k].specobjid.map(ix.d4000_n_err))
    pickle.dump(d, open(CACHE,"wb"))
    return d

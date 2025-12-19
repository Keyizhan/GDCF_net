
import os, sys, json
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.insert(0, r'd:\eyes data\1')

from dataset_cf_faf import _norm_name, NAME_ALIAS
from datasets.dataset_master import RetinaCFFAFDataset

codebook_dir = Path("datasets/codebook_matrices")
lookup = {}
for entry in sorted(os.scandir(r'd:\eyes data\d'), key=lambda e: e.name):
    if not entry.is_dir(): continue
    parts = entry.name.strip().split()
    if len(parts) < 2: continue
    lat = parts[-1].lower()
    if lat not in {"od","os"}: continue
    name_norm = NAME_ALIAS.get(_norm_name(" ".join(parts[:-1])), _norm_name(" ".join(parts[:-1])))
    key = (name_norm, lat)
    idx = len(lookup)
    npz = f"sample_{idx:04d}.npz"
    cf_npz = codebook_dir/"CF"/npz
    faf_npz = codebook_dir/"FAF"/npz
    lookup[key] = (cf_npz.exists(), faf_npz.exists())

ds = RetinaCFFAFDataset(r'd:\eyes data\d', r'd:\eyes data\PatientInfo.csv')
miss = []
for i in range(min(10, len(ds))):
    s = ds[i]
    key = (NAME_ALIAS.get(_norm_name(s["name"]), _norm_name(s["name"])), s["laterality"])
    ok = lookup.get(key, (False, False))
    miss.append({"idx": i, "name": s["name"], "lat": s["laterality"], "cf_npz": ok[0], "faf_npz": ok[1]})
print(json.dumps(miss, ensure_ascii=False, indent=2))

import os
from typing import List, Dict, Any, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import torchvision.transforms as T


def _norm_name(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


NAME_ALIAS = {
    "akyurek kamile": "akyurek kamıle",
    "arabaci isil": "isil arabacı",
    "avcioglu saliha": "avcioglu saliha sevgi",
    "bolat belozoglu": "bolat belezoglu",
    "cekilmis ummugulsu": "cekilmis ummugulsum",
    "ceyhan erif beril": "ceyhan elif beril",
    "ciftci emine": "cifci emine",
    "coskun aysun": "cosgun aysun",
    "dede emre": "dede emre kadir",
    "demirkiran omer kadir": "demirkiran kadir",
    "dhiblawe halime hassan": "dhiblawe halima hassan",
    "eseke ibrahi sultan": "eseke ibrahim sultan",
    "guner nuri yilmaz": "guner nuri yılmaz",
    "gurtekin kadriye": "gurtekın kadrıye",
    "karadag habibe": "karadag habıbe",
    "karasu remzi": "karasu remzı",
    "onalmehmet atilla": "onal mehmet atilla",
    "topra mine": "toprak mine",
    "tufekci eylem": "tufekcı eylem",
    "tuncay figen": "figen tuncay",
    "turmen cavid": "turkmen cavit",
    "uyar ursat": "uyar kursat",
    "yazici ali aan": "yazici ali kaan",
    "yildizhan huseyin": "yildizhan huseyin dorukhan",
    "yusel zeynep": "yuksel zeynep",
    "zengin nuhet": "zengin nukhet",
}


class RetinaCFFAFDataset(Dataset):
    def __init__(
        self,
        image_root: str,
        patient_info_csv: str,
        cf_transform: Optional[T.Compose] = None,
        faf_transform: Optional[T.Compose] = None,
    ):
        super().__init__()
        self.image_root = image_root
        
        self.cf_transform = cf_transform or T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])
        self.faf_transform = faf_transform or T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])
        
        self.samples: List[Dict[str, Any]] = []
        self._build_index(patient_info_csv)

    def _build_index(self, patient_info_csv: str):
        df = pd.read_csv(patient_info_csv)
        if "sex" in df.columns:
            df = df.rename(columns={"sex": "age"})
        
        df["name_norm"] = df["name"].apply(_norm_name)
        df["laterality"] = df["laterality"].astype(str).str.lower().str.strip()
        
        key_to_row = {(row["name_norm"], row["laterality"]): i for i, row in df.iterrows()}
        
        missing = []
        for entry in os.scandir(self.image_root):
            if not entry.is_dir() or entry.name.lower() == "desktop.ini":
                continue
            
            parts = entry.name.strip().split()
            if len(parts) < 2:
                continue
            
            last_token = parts[-1].lower()
            if last_token not in {"od", "os"}:
                continue
            
            laterality = last_token
            name = " ".join(parts[:-1])
            name_norm = NAME_ALIAS.get(_norm_name(name), _norm_name(name))
            key = (name_norm, laterality)
            
            if key not in key_to_row:
                missing.append({"folder": entry.name, "name_norm": name_norm, "laterality": laterality})
                continue
            
            row = df.iloc[key_to_row[key]]
            if "subfoveal thickness" not in row or pd.isna(row["subfoveal thickness"]):
                continue
            
            img_files = sorted([f.name for f in os.scandir(entry.path) 
                               if f.is_file() and f.name.lower().endswith(".jpg")])
            if len(img_files) < 2:
                continue
            
            gender_raw = str(row.get("gender", "")).strip().lower()
            gender_id = 1.0 if gender_raw in {"k", "f", "female"} else 0.0
            
            self.samples.append({
                "name": name,
                "name_norm": name_norm,
                "laterality": laterality,
                "cf_path": os.path.join(entry.path, img_files[0]),
                "faf_path": os.path.join(entry.path, img_files[1]),
                "thickness": float(row["subfoveal thickness"]),
                "clinical": [gender_id, float(row.get("age", 0.0)), 
                            float(row.get("spherical equivalent", 0.0))],
            })
        
        if not self.samples:
            raise RuntimeError(f"No valid samples found in {self.image_root}")
        
        if missing:
            print(f"[Dataset] Warning: {len(missing)} folders skipped (no CSV match)")
        print(f"[Dataset] Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        
        cf_img = Image.open(sample["cf_path"]).convert("RGB")
        faf_img = Image.open(sample["faf_path"]).convert("L")
        
        return {
            "cf": self.cf_transform(cf_img),
            "faf": self.faf_transform(faf_img),
            "thickness": torch.tensor(sample["thickness"], dtype=torch.float32),
            "clinical": torch.tensor(sample["clinical"], dtype=torch.float32),
            "name": sample["name"],
            "laterality": sample["laterality"],
        }





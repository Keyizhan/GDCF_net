import os
from typing import List, Dict, Any, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import torchvision.transforms as T


def _norm_name(s: str) -> str:
    s = str(s).strip().lower()
    return " ".join(s.split())


# 手工别名表: 将部分文件夹里的 name_norm 映射到 CSV 中的标准写法
NAME_ALIAS = {
    # akyurek kamile -> akyurek kamıle
    "akyurek kamile": "akyurek kamıle",
    # arabaci isil -> isil arabacı
    "arabaci isil": "isil arabacı",
    # avcioglu saliha -> avcioglu saliha sevgi
    "avcioglu saliha": "avcioglu saliha sevgi",
    # bolat belozoglu -> bolat belezoglu
    "bolat belozoglu": "bolat belezoglu",
    # caglar baba -> (无对应, 保留原样)
    # cekilmis ummugulsu -> cekilmis ummugulsum
    "cekilmis ummugulsu": "cekilmis ummugulsum",
    # ceyhan erif beril -> ceyhan elif beril
    "ceyhan erif beril": "ceyhan elif beril",
    # ciftci emine -> cifci emine
    "ciftci emine": "cifci emine",
    # coskun aysun -> cosgun aysun
    "coskun aysun": "cosgun aysun",
    # dede emre -> dede emre kadir
    "dede emre": "dede emre kadir",
    # demirkiran omer kadir -> demirkiran kadir
    "demirkiran omer kadir": "demirkiran kadir",
    # dhiblawe halime hassan -> dhiblawe halima hassan
    "dhiblawe halime hassan": "dhiblawe halima hassan",
    # eseke ibrahi sultan -> eseke ibrahim sultan
    "eseke ibrahi sultan": "eseke ibrahim sultan",
    # evni meral -> evni meral (CSV 只有 od, 但名字一致, laterality 决定是否匹配)
    # gence almila -> gence almila
    # guner nuri yilmaz -> guner nuri yılmaz
    "guner nuri yilmaz": "guner nuri yılmaz",
    # gurtekin kadriye -> gurtekın kadrıye
    "gurtekin kadriye": "gurtekın kadrıye",
    # karadag habibe -> karadag habıbe
    "karadag habibe": "karadag habıbe",
    # karasu remzi -> karasu remzı
    "karasu remzi": "karasu remzı",
    # onalmehmet atilla -> onal mehmet atilla
    "onalmehmet atilla": "onal mehmet atilla",
    # topra mine -> toprak mine
    "topra mine": "toprak mine",
    # tufekci eylem -> tufekcı eylem
    "tufekci eylem": "tufekcı eylem",
    # tuncay figen -> figen tuncay
    "tuncay figen": "figen tuncay",
    # turmen cavid -> turkmen cavit
    "turmen cavid": "turkmen cavit",
    # uyar ursat -> uyar kursat
    "uyar ursat": "uyar kursat",
    # varlik sabah -> varlik mehmet fatih (可能同一人, 但不完全确定, 暂不映射)
    # yazici ali aan -> yazici ali kaan
    "yazici ali aan": "yazici ali kaan",
    # yildizhan huseyin -> yildizhan huseyin dorukhan
    "yildizhan huseyin": "yildizhan huseyin dorukhan",
    # yusel zeynep -> yuksel zeynep
    "yusel zeynep": "yuksel zeynep",
    # zengin nuhet -> zengin nukhet
    "zengin nuhet": "zengin nukhet",
}


class RetinaCFFAFDataset(Dataset):
    """CF + FAF + subfoveal thickness 数据集加载器.

    - 扫描 `image_root` 下的子目录 `[name] [laterality]/`.
    - 每个子目录中寻找 2 张 .jpg 图像:
        - 按文件名排序, 第 1 张视为 CF (RGB), 第 2 张视为 FAF (灰度).
    - 与 `PatientInfo.csv` 通过 (name, laterality) 关联, 取 `subfoveal thickness` 作为标签.
    """

    def __init__(
        self,
        image_root: str,
        patient_info_csv: str,
        cf_transform: Optional[T.Compose] = None,
        faf_transform: Optional[T.Compose] = None,
    ) -> None:
        super().__init__()
        self.image_root = image_root
        self.patient_info_csv = patient_info_csv

        self.cf_transform = cf_transform
        self.faf_transform = faf_transform

        if self.cf_transform is None:
            self.cf_transform = T.Compose(
                [
                    T.Resize((224, 224)),
                    T.ToTensor(),
                ]
            )
        if self.faf_transform is None:
            self.faf_transform = T.Compose(
                [
                    T.Resize((224, 224)),
                    T.ToTensor(),  # 会返回 [1, H, W]
                ]
            )

        self.samples: List[Dict[str, Any]] = []
        self._build_index()

    def _build_index(self) -> None:
        # 读取 PatientInfo.csv
        df = pd.read_csv(self.patient_info_csv)
        # sex 字段实际上是 age
        if "sex" in df.columns:
            df = df.rename(columns={"sex": "age"})

        # 统一字符串格式
        df["name_norm"] = df["name"].apply(_norm_name)
        df["laterality"] = df["laterality"].astype(str).str.lower().str.strip()

        # 建立 (name_norm, laterality) -> 行索引 映射
        key_to_row = {
            (row["name_norm"], row["laterality"]): i
            for i, row in df.iterrows()
        }

        missing_entries = []  # 记录在 CSV 中找不到标签的目录

        # 扫描图像目录
        for entry in os.scandir(self.image_root):
            if not entry.is_dir():
                continue

            dirname = entry.name  # 例如 "abiova aydana od"
            if dirname.lower() in {"desktop.ini"}:
                continue

            parts = dirname.strip().split()
            if len(parts) < 2:
                continue

            last_token = parts[-1].lower()
            if last_token in {"od", "os"}:
                laterality = last_token
                name = " ".join(parts[:-1])
            else:
                # 眼别未知先跳过, 如有需要后续可特殊处理
                continue

            name_norm = _norm_name(name)
            # 如果在别名字典中, 先映射到 CSV 中的标准写法
            name_norm = NAME_ALIAS.get(name_norm, name_norm)
            key = (name_norm, laterality)

            # 匹配 PatientInfo 中的记录
            if key not in key_to_row:
                missing_entries.append(
                    {
                        "folder": dirname,
                        "name": name,
                        "name_norm": name_norm,
                        "laterality": laterality,
                    }
                )
                continue

            row = df.iloc[key_to_row[key]]
            if "subfoveal thickness" not in row:
                continue

            # 预测目标: subfoveal thickness (仅作为标签, 不作为输入特征)
            target = float(row["subfoveal thickness"])

            # 额外临床特征: gender, age, spherical equivalent
            # gender 编码为 0/1, 其他未知映射为 0
            gender_raw = str(row.get("gender", "")).strip().lower()
            if gender_raw in {"e", "m", "male"}:
                gender_id = 0.0
            elif gender_raw in {"k", "f", "female"}:
                gender_id = 1.0
            else:
                gender_id = 0.0

            age = float(row.get("age", 0.0))
            spherical_eq = float(row.get("spherical equivalent", 0.0))

            # 获取子目录中的 jpg 文件
            img_files = [
                f.name
                for f in os.scandir(entry.path)
                if f.is_file() and f.name.lower().endswith(".jpg")
            ]
            if len(img_files) < 2:
                # 要求两张图 (CF + FAF)
                continue

            img_files = sorted(img_files)
            cf_file = img_files[0]
            faf_file = img_files[1]

            cf_path = os.path.join(entry.path, cf_file)
            faf_path = os.path.join(entry.path, faf_file)

            self.samples.append(
                {
                    "name": name,
                    "name_norm": name_norm,
                    "laterality": laterality,
                    "cf_path": cf_path,
                    "faf_path": faf_path,
                    "thickness": target,
                    # 仅包含非厚度临床变量
                    "clinical": [gender_id, age, spherical_eq],
                }
            )

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid samples found under {self.image_root}. Please check directory structure and CSV."
            )

        if missing_entries:
            print(
                f"[RetinaCFFAFDataset] Warning: {len(missing_entries)} folders had no matching PatientInfo entry and were skipped."
            )
            print("[RetinaCFFAFDataset] Missing entries (folder -> (name_norm, laterality)):")
            for m in missing_entries:
                print(
                    f"  - {m['folder']} -> (name_norm='{m['name_norm']}', laterality='{m['laterality']}')"
                )

        print(f"[RetinaCFFAFDataset] Found {len(self.samples)} samples.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        cf_path = sample["cf_path"]
        faf_path = sample["faf_path"]

        # 加载 CF 图 (RGB)
        cf_img = Image.open(cf_path).convert("RGB")
        cf_tensor = self.cf_transform(cf_img)  # [3, H, W]

        # 加载 FAF 图 (灰度)
        faf_img = Image.open(faf_path).convert("L")
        faf_tensor = self.faf_transform(faf_img)  # [1, H, W]

        thickness = torch.tensor(sample["thickness"], dtype=torch.float32)
        clinical = torch.tensor(sample["clinical"], dtype=torch.float32)

        return {
            "cf": cf_tensor,
            "faf": faf_tensor,
            "thickness": thickness,
            "clinical": clinical,
            "name": sample["name"],
            "laterality": sample["laterality"],
        }


if __name__ == "__main__":
    # 简单自测: 扫描数据集, 打印一个 batch 的形状
    image_root = r"d:\eyes data\d"
    patient_csv = r"d:\eyes data\PatientInfo.csv"

    dataset = RetinaCFFAFDataset(
        image_root=image_root,
        patient_info_csv=patient_csv,
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    batch = next(iter(loader))
    print("CF batch shape:", batch["cf"].shape)
    print("FAF batch shape:", batch["faf"].shape)
    print("Thickness shape:", batch["thickness"].shape)
    print("Names:", batch["name"])
    print("Laterality:", batch["laterality"])

"""混合数据集: 辅助单模态CF + 主任务配对CF+FAF

结合:
- 辅助数据集 (baseline/figures): 2951个单模态CF图像
- 主任务数据集 (d/): 约300对配对CF+FAF图像
"""

import os
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image
import torchvision.transforms as T


class MixedCFFAFDataset(Dataset):
    """混合训练数据集: 辅助单模态 + 主任务配对"""
    
    def __init__(
        self,
        # 辅助数据集参数
        aux_csv_path: str,
        aux_figures_dir: str,
        # 主任务数据集参数
        main_image_root: str,
        main_patient_csv: str,
        # 变换
        cf_transform: Optional[T.Compose] = None,
        faf_transform: Optional[T.Compose] = None,
        mode: str = 'train',
    ):
        super().__init__()
        
        self.aux_csv_path = aux_csv_path
        self.aux_figures_dir = aux_figures_dir
        self.main_image_root = main_image_root
        self.main_patient_csv = main_patient_csv
        self.mode = mode
        
        # 默认变换
        if cf_transform is None:
            cf_transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        if faf_transform is None:
            faf_transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.5], std=[0.5]),
            ])
        
        self.cf_transform = cf_transform
        self.faf_transform = faf_transform
        
        # 加载辅助数据
        self.aux_samples = self._load_aux_data()
        # 加载主任务配对数据
        self.main_samples = self._load_main_data()
        
        # 合并索引
        self.total_aux = len(self.aux_samples)
        self.total_main = len(self.main_samples)
        self.total_samples = self.total_aux + self.total_main
        
        print(f"[MixedDataset] Loaded {self.total_aux} auxiliary CF samples")
        print(f"[MixedDataset] Loaded {self.total_main} main paired CF+FAF samples")
        print(f"[MixedDataset] Total: {self.total_samples} samples")
    
    def _load_aux_data(self) -> List[Dict[str, Any]]:
        """加载辅助数据集 (单模态CF)"""
        df = pd.read_csv(self.aux_csv_path)
        samples = []
        
        for _, row in df.iterrows():
            photo = row['photo']
            img_path = os.path.join(self.aux_figures_dir, photo)
            
            if not os.path.exists(img_path):
                continue
            
            # CCT作为标签 (已归一化)
            cct = float(row['Actual CCT'])
            
            samples.append({
                'cf_path': img_path,
                'faf_path': None,
                'label': cct,
                'is_paired': False,
                'data_type': 'aux'
            })
        
        return samples
    
    def _load_main_data(self) -> List[Dict[str, Any]]:
        """加载主任务配对数据 (CF+FAF)"""
        # 添加路径以导入dataset_cf_faf
        import sys
        sys.path.insert(0, r"d:\eyes data\1")
        from dataset_cf_faf import _norm_name, NAME_ALIAS
        
        df = pd.read_csv(self.main_patient_csv)
        if "sex" in df.columns:
            df = df.rename(columns={"sex": "age"})
        
        df["name_norm"] = df["name"].apply(_norm_name)
        df["laterality"] = df["laterality"].astype(str).str.lower().str.strip()
        
        key_to_row = {
            (row["name_norm"], row["laterality"]): i
            for i, row in df.iterrows()
        }
        
        samples = []
        
        for entry in os.scandir(self.main_image_root):
            if not entry.is_dir():
                continue
            
            dirname = entry.name
            parts = dirname.strip().split()
            if len(parts) < 2:
                continue
            
            last_token = parts[-1].lower()
            if last_token not in {"od", "os"}:
                continue
            
            laterality = last_token
            name = " ".join(parts[:-1])
            name_norm = _norm_name(name)
            name_norm = NAME_ALIAS.get(name_norm, name_norm)
            key = (name_norm, laterality)
            
            if key not in key_to_row:
                continue
            
            row = df.iloc[key_to_row[key]]
            if "subfoveal thickness" not in row:
                continue
            
            thickness = float(row["subfoveal thickness"])
            
            # 获取图像文件
            img_files = [
                f.name for f in os.scandir(entry.path)
                if f.is_file() and f.name.lower().endswith(".jpg")
            ]
            if len(img_files) < 2:
                continue
            
            img_files = sorted(img_files)
            cf_path = os.path.join(entry.path, img_files[0])
            faf_path = os.path.join(entry.path, img_files[1])
            
            samples.append({
                'cf_path': cf_path,
                'faf_path': faf_path,
                'label': thickness,
                'is_paired': True,
                'data_type': 'main'
            })
        
        return samples
    
    def __len__(self) -> int:
        return self.total_samples
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # 判断是辅助数据还是主任务数据
        if idx < self.total_aux:
            sample = self.aux_samples[idx]
        else:
            sample = self.main_samples[idx - self.total_aux]
        
        # 加载CF图像
        cf_img = Image.open(sample['cf_path']).convert('RGB')
        cf_tensor = self.cf_transform(cf_img)
        
        # 加载FAF图像 (如果存在)
        if sample['faf_path'] is not None:
            faf_img = Image.open(sample['faf_path']).convert('L')
            faf_tensor = self.faf_transform(faf_img)
        else:
            # 辅助数据没有FAF，返回None或占位符
            faf_tensor = torch.zeros(1, 224, 224)
        
        return {
            'cf': cf_tensor,
            'faf': faf_tensor,
            'label': torch.tensor(sample['label'], dtype=torch.float32),
            'is_paired': sample['is_paired'],
            'data_type': sample['data_type'],
        }


class MixedBatchSampler(Sampler):
    """混合批次采样器: 确保每个batch包含辅助数据和配对数据"""
    
    def __init__(
        self,
        aux_size: int,
        main_size: int,
        batch_size: int = 16,
        main_ratio: float = 0.25,
        shuffle: bool = True,
    ):
        self.aux_size = aux_size
        self.main_size = main_size
        self.batch_size = batch_size
        self.main_ratio = main_ratio
        self.shuffle = shuffle
        
        # 每个batch中配对数据的数量
        self.main_per_batch = int(batch_size * main_ratio)
        self.aux_per_batch = batch_size - self.main_per_batch
        
        # 计算总batch数 (以辅助数据为基准)
        self.num_batches = aux_size // self.aux_per_batch
    
    def __iter__(self):
        # 辅助数据索引
        if self.shuffle:
            aux_indices = np.random.permutation(self.aux_size)
        else:
            aux_indices = np.arange(self.aux_size)
        
        # 主任务数据索引 (过采样，因为数量少)
        main_indices = np.random.choice(
            self.main_size,
            size=self.num_batches * self.main_per_batch,
            replace=True
        )
        
        for i in range(self.num_batches):
            batch = []
            
            # 添加辅助数据
            aux_start = i * self.aux_per_batch
            aux_end = (i + 1) * self.aux_per_batch
            batch.extend(aux_indices[aux_start:aux_end].tolist())
            
            # 添加配对数据 (索引需要偏移)
            main_start = i * self.main_per_batch
            main_end = (i + 1) * self.main_per_batch
            batch.extend((main_indices[main_start:main_end] + self.aux_size).tolist())
            
            yield batch
    
    def __len__(self) -> int:
        return self.num_batches


if __name__ == "__main__":
    # 测试数据加载
    dataset = MixedCFFAFDataset(
        aux_csv_path=r"d:\eyes data\baseline\processed_data\processed_data.csv",
        aux_figures_dir=r"d:\eyes data\baseline\figures",
        main_image_root=r"d:\eyes data\d",
        main_patient_csv=r"d:\eyes data\PatientInfo.csv",
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # 测试采样器
    sampler = MixedBatchSampler(
        aux_size=dataset.total_aux,
        main_size=dataset.total_main,
        batch_size=16,
        main_ratio=0.25,
    )
    
    print(f"Number of batches: {len(sampler)}")
    
    # 测试一个batch
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)
    
    batch = next(iter(loader))
    print(f"\nBatch CF shape: {batch['cf'].shape}")
    print(f"Batch FAF shape: {batch['faf'].shape}")
    print(f"Batch labels: {batch['label'].shape}")
    print(f"Is paired: {batch['is_paired']}")
    print(f"Data types: {batch['data_type']}")

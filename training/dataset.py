import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from typing import List, Optional


class SkinConditionDataset(Dataset):
    """
    Multi-label skin condition dataset.

    Expected CSV format:
        image,acne,pigmentation,dryness,wrinkles
        img001.jpg,1,0,1,0
        img002.jpg,0,1,0,1

    Each label column is binary (0 or 1).
    """

    def __init__(
        self,
        csv_path: str,
        images_dir: str,
        label_columns: List[str],
        transform: Optional[transforms.Compose] = None,
    ):
        self.df = pd.read_csv(csv_path)
        self.images_dir = images_dir
        self.label_columns = label_columns
        self.transform = transform

        # Validate columns exist
        missing = [c for c in label_columns if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, row["image"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        labels = torch.tensor(
            [float(row[col]) for col in self.label_columns],
            dtype=torch.float32,
        )
        return image, labels

    def get_pos_weights(self) -> torch.Tensor:
        """
        Compute positive class weights for BCEWithLogitsLoss
        to handle class imbalance.
        weight_j = num_neg_j / num_pos_j
        """
        labels = self.df[self.label_columns].values
        pos_counts = labels.sum(axis=0)
        neg_counts = len(labels) - pos_counts
        weights = neg_counts / (pos_counts + 1e-6)
        return torch.tensor(weights, dtype=torch.float32)

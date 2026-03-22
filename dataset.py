import numpy as np
import torch
from torch.utils.data import Dataset

from utils import is_pinyin_label, tokenize_pinyin_syllables

class ASRDataset(Dataset):
    def __init__(self, list_path, token2idx):
        self.data = []
        self.token2idx = token2idx

        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                path, label = line.strip().split("\t")
                if not is_pinyin_label(label):
                    continue
                self.data.append((path, label))

    def __len__(self):
        return len(self.data)

    def text_to_int(self, text):
        # 把拼音音节序列 → token id 序列
        tokens = tokenize_pinyin_syllables(text)
        ids = [self.token2idx[t] for t in tokens if t in self.token2idx]
        return ids

    def __getitem__(self, idx):
        path, label = self.data[idx]

        # 读取 MFCC
        x = np.load(path)              # (T, 13)
        # 归一化：每条样本做零均值、单位方差，提升 CTC 收敛稳定性
        x = (x - x.mean()) / (x.std() + 1e-5)
        x = torch.tensor(x, dtype=torch.float32)

        # 文本 → 数字序列
        y = self.text_to_int(label)
        y = torch.tensor(y, dtype=torch.long)

        return x, y
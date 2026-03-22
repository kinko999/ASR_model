import torch

import re
from typing import List


PANYIN_TOKEN_RE = re.compile(r"^[A-Za-z\u00fc\u00dc\u0076\u0056:]+[0-5]$")  # 末尾 0-5 为声调


def tokenize_pinyin_syllables(label: str) -> List[str]:
    """
    将 THCHS30 的拼音标注（如：jie2 zhi3 jin1 ...）按空格切成“音节 token”序列。
    """
    if label is None:
        return []
    label = label.strip()
    if not label:
        return []
    # 以空白分隔音节（任务要求：音节级）
    return [t for t in label.split() if t]


def is_pinyin_label(label: str) -> bool:
    """
    粗筛 train_list 中的拼音标注：
    1) 按空格切 token
    2) token 必须都形如 <字母/ü/冒号+声调数字(1-5)>
    """
    tokens = tokenize_pinyin_syllables(label)
    if not tokens:
        return False
    # 中文句子通常没有空格；如果有空格且至少包含一个合法音节 token，则认为是拼音行
    valid = [t for t in tokens if PANYIN_TOKEN_RE.match(t)]
    return (" " in label or "\t" in label) and len(valid) >= 1

def build_vocab(list_path):
    tokens_set = set()

    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            _, label = line.strip().split("\t")
            if not is_pinyin_label(label):
                continue
            for tok in tokenize_pinyin_syllables(label):
                if PANYIN_TOKEN_RE.match(tok):
                    tokens_set.add(tok)

    tokens = sorted(list(tokens_set))

    token2idx = {t: i + 1 for i, t in enumerate(tokens)}  # 0给CTC blank
    idx2token = {i: t for t, i in token2idx.items()}

    return token2idx, idx2token


def collate_fn(batch):
    xs, ys = zip(*batch)

    x_lens = [x.shape[0] for x in xs]
    y_lens = [len(y) for y in ys]

    max_x = max(x_lens)

    padded_x = []
    for x in xs:
        pad = torch.zeros(max_x - x.shape[0], x.shape[1])
        padded_x.append(torch.cat([x, pad], dim=0))

    padded_x = torch.stack(padded_x)

    ys = torch.cat(ys)

    return padded_x, ys, torch.tensor(x_lens), torch.tensor(y_lens)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os

from dataset import ASRDataset
from model import ASRConformerModel as ASRModel
from utils import build_vocab, collate_fn

# ======================
# 参数
# ======================
BATCH_SIZE = 8
# 训练轮数可通过环境变量覆盖（方便快速验证）
EPOCHS = int(os.environ.get("EPOCHS", "200"))
# 学习率可通过环境变量覆盖
LR = float(os.environ.get("LR", "1e-4"))

train_list = "train_list.txt"
model_save_path = "asr_model.pth"

# 允许用环境变量跳过训练，只做推理/解码测试：
# `TRAIN=0 python train.py`
DO_TRAIN = os.environ.get("TRAIN", "1") == "1"

# ======================
# 设备
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)

# ======================
# 构建字典
# ======================
token2idx, idx2token = build_vocab(train_list)
vocab_size = len(token2idx) + 1  # 0 是 blank

print("词表大小:", vocab_size)

# ======================
# 数据集
# ======================
dataset = ASRDataset(train_list, token2idx)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    # 训练时需要随机打乱；评估/推理时关闭打乱，保证 CER 对比可复现
    shuffle=DO_TRAIN,
    collate_fn=collate_fn
)

print("数据量:", len(dataset))

# ======================
# 模型
# ======================
model = ASRModel(input_dim=13, vocab_size=vocab_size).to(device)

criterion = nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
lr_scheduler = None
if DO_TRAIN:
    # 根据 avg_loss 自动降学习率，避免训练后期震荡
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

# ======================
# 训练
# ======================
if DO_TRAIN:
    # 如果已有模型权重，优先做微调（避免从头浪费时间）
    if os.path.exists(model_save_path):
        print("检测到已保存模型，开始在其基础上微调:", model_save_path)
        try:
            model.load_state_dict(torch.load(model_save_path, map_location=device))
        except RuntimeError as e:
            # vocab_size（词表）发生变化时会报维度不匹配
            print("加载失败（可能是词表变化导致维度不匹配），将从头训练。原因：", str(e)[:200])

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for i, (x, y, x_lens, y_lens) in enumerate(loader):
            x = x.to(device)        # (B, T, 13)
            y = y.to(device)

            # 前向传播
            out = model(x)          # (B, T, V)

            # CTC要求：(T, B, V)
            out = out.permute(1, 0, 2)

            # 与 model.py 中 MaxPool2d(kernel=2, stride=2) 对齐：时间维长度减半
            input_lengths = torch.clamp(x_lens // 2, min=1)
            loss = criterion(out, y, input_lengths, y_lens)

            optimizer.zero_grad()
            loss.backward()
            # 避免 CTC 在部分 batch 上梯度过大导致不稳定
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()

            if i % 10 == 0:
                print(f"Epoch {epoch+1} | Step {i} | Loss {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"\n🔥 Epoch {epoch+1} 完成 | 平均Loss: {avg_loss:.4f}\n")

        if lr_scheduler is not None:
            lr_scheduler.step(avg_loss)

        # ======================
        # 保存模型
        # ======================
        torch.save(model.state_dict(), model_save_path)
        print("模型已保存:", model_save_path)
else:
    print("跳过训练，加载已保存模型:", model_save_path)
    try:
        model.load_state_dict(torch.load(model_save_path, map_location=device))
    except RuntimeError as e:
        # vocab_size（词表）发生变化时会报维度不匹配
        print("加载失败（可能是词表变化导致维度不匹配），将使用随机初始化模型进行 sanity check。原因：", str(e)[:200])


# ======================
# 简单测试（看模型有没有输出）
# ======================
print("\n开始简单测试...")

model.eval()

# 随机取一个样本
x, y = dataset[0]

# 加batch维度
x = x.unsqueeze(0).to(device)

# 前向传播
with torch.no_grad():
    out = model(x)  # (1, T, vocab_size)

# 取最大概率
pred = out.argmax(dim=-1)[0].cpu().numpy()

# ===== CTC解码（去重 + 去blank）=====
pred_tokens = []
prev = -1
for p in pred:
    if p != prev and p != 0:  # 0是blank
        pred_tokens.append(p)
    prev = p

# ===== 转成拼音 token 文本（空格分隔）=====
pred_text = " ".join([idx2token[int(i)] for i in pred_tokens])
true_text = " ".join([idx2token[int(i.item())] for i in y])

print("真实:", true_text)
print("预测:", pred_text)

def ctc_decode_ids(output, blank_id=0):
    """
    greedy decode：返回折叠后的 token id 序列（去掉 blank + 去重）。
    output: (T, V)
    """
    pred = torch.argmax(output, dim=-1).cpu().numpy()
    result = []
    prev = None
    for p in pred:
        p = int(p)
        if p != blank_id and (prev is None or p != prev):
            result.append(p)
        prev = p
    return result

def ids_to_text(ids, idx2token):
    return " ".join([idx2token[i] for i in ids])

def ctc_decode(output, idx2token, blank_id=0):
    ids = ctc_decode_ids(output, blank_id=blank_id)
    return ids_to_text(ids, idx2token)

def ctc_prefix_beam_search(log_probs, idx2token, beam_width=10, blank_id=0):
    """
    简单版 CTC prefix beam search，用于替代贪心 decode。
    log_probs: (T, V) 的 log 概率（模型输出已是 log_softmax）。
    """
    import math

    log_probs = log_probs.cpu().numpy()
    T, V = log_probs.shape

    def lse(a, b):
        # 稳定版 log(exp(a)+exp(b))
        if a < b:
            return b + math.log1p(math.exp(a - b))
        return a + math.log1p(math.exp(b - a))

    neg_inf = -1e30
    # prefix(tuple[int,...]) -> (p_blank, p_nonblank)
    beams = {(): (0.0, neg_inf)}

    for t in range(T):
        lp = log_probs[t]  # (V,)

        topk = int(min(beam_width, V))
        top_ids = lp.argsort()[-topk:][::-1].tolist()
        # 确保 blank 一定参与扩展（CTC 对 blank 很关键）
        if blank_id not in top_ids and top_ids:
            top_ids[-1] = blank_id

        new_beams = {}
        for prefix, (p_b, p_nb) in beams.items():
            for k in top_ids:
                p = float(lp[k])

                if k == blank_id:
                    # blank 不改变前缀
                    pb_exist, pnb_exist = new_beams.get(prefix, (neg_inf, neg_inf))
                    pb_new = lse(pb_exist, p_b + p)
                    pb_new = lse(pb_new, p_nb + p)
                    new_beams[prefix] = (pb_new, pnb_exist)
                    continue

                last = prefix[-1] if len(prefix) > 0 else None

                if k == last:
                    # 延续相同 token：既可以来自 nonblank，也可以来自 blank
                    new_prefix = prefix
                    pb_exist, pnb_exist = new_beams.get(new_prefix, (neg_inf, neg_inf))
                    pnb_new = lse(pnb_exist, p_nb + p)
                    pnb_new = lse(pnb_new, p_b + p)
                    new_beams[new_prefix] = (pb_exist, pnb_new)
                else:
                    # 扩展新 token：k != last(prefix)，新前缀=prefix+k
                    # 来自上一时刻的 blank 或 nonblank 都可能（只要 k != last，不会触发重复折叠）
                    new_prefix = prefix + (int(k),)
                    pb_exist, pnb_exist = new_beams.get(new_prefix, (neg_inf, neg_inf))
                    pnb_new = lse(pnb_exist, p_b + p)
                    pnb_new = lse(pnb_new, p_nb + p)
                    new_beams[new_prefix] = (pb_exist, pnb_new)

        # 保留最佳 beams
        def beam_score(item):
            _, (pb, pnb) = item
            return lse(pb, pnb)

        beams = dict(sorted(new_beams.items(), key=beam_score, reverse=True)[:beam_width])

    best_prefix = max(beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]))[0]
    return ids_to_text(list(best_prefix), idx2token)


def edit_distance_token_list(a_tokens, b_tokens) -> int:
    """token 序列的编辑距离（Levenshtein distance）。"""
    n, m = len(a_tokens), len(b_tokens)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ai = a_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # delete
                dp[i][j - 1] + 1,        # insert
                dp[i - 1][j - 1] + cost,  # substitute
            )
    return dp[n][m]


# 批量评估（计算平均 WER，token 级）
EVAL_NUM = int(os.environ.get("EVAL_NUM", "50"))  # 评估样本数
BEAM_WIDTH = int(os.environ.get("BEAM_WIDTH", "20"))
print(f"\n开始评估：EVAL_NUM={EVAL_NUM}, BEAM_WIDTH={BEAM_WIDTH}")

model.eval()

wer_greedy_sum = 0.0
wer_beam_sum = 0.0
num_samples = 0

shown = 0

with torch.no_grad():
    for x, y_cat, x_lens, y_lens in loader:
        x = x.to(device)
        out_batch = model(x)  # (B, T', V)  已是 log_softmax

        offset_y = 0
        bsz = x.size(0)

        for i in range(bsz):
            y_len_i = int(y_lens[i].item())
            x_len_i = int(x_lens[i].item())
            input_length_i = int(max(1, x_len_i // 2))

            y_slice = y_cat[offset_y: offset_y + y_len_i].cpu().numpy().tolist()
            offset_y += y_len_i

            true_tokens = [idx2token[int(tok)] for tok in y_slice]

            out_i = out_batch[i, :input_length_i]  # (T', V)
            greedy_text = ctc_decode(out_i, idx2token, blank_id=0)
            beam_text = ctc_prefix_beam_search(out_i, idx2token, beam_width=BEAM_WIDTH, blank_id=0)

            greedy_tokens = [t for t in greedy_text.split() if t]
            beam_tokens = [t for t in beam_text.split() if t]

            den = max(1, len(true_tokens))
            wer_greedy_sum += edit_distance_token_list(true_tokens, greedy_tokens) / den
            wer_beam_sum += edit_distance_token_list(true_tokens, beam_tokens) / den

            num_samples += 1

            if shown < 3:
                print(f"\n[样本 {num_samples}]")
                print("真实:", " ".join(true_tokens))
                print("贪心:", greedy_text)
                print("beam :", beam_text)
                shown += 1

            if num_samples >= EVAL_NUM:
                break

        if num_samples >= EVAL_NUM:
            break

wer_greedy_avg = wer_greedy_sum / max(1, num_samples)
wer_beam_avg = wer_beam_sum / max(1, num_samples)
print(f"\n平均 WER(贪心)={wer_greedy_avg:.4f}")
print(f"平均 WER(beam )={wer_beam_avg:.4f}")
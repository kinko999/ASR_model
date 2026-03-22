import os
import random
import numpy as np

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops

from utils import build_vocab, tokenize_pinyin_syllables, is_pinyin_label
from ms_model import ASRCTCModel


def edit_distance_token_list(a_tokens, b_tokens) -> int:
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
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def greedy_decode_ids(log_probs_bt_c, blank_id=0):
    lp = log_probs_bt_c
    if hasattr(log_probs_bt_c, "asnumpy"):
        lp = log_probs_bt_c.asnumpy()
    lp = np.asarray(lp, dtype=np.float32)
    pred = np.argmax(lp, axis=-1).tolist()
    out, prev = [], None
    for p in pred:
        if p != blank_id and (prev is None or p != prev):
            out.append(int(p))
        prev = p
    return out


def ctc_prefix_beam_search_ids(log_probs_bt_v, beam_width=10, blank_id=0, len_penalty=0.0):
    import math
    lp = log_probs_bt_v.astype(np.float32)
    T, V = lp.shape

    def lse(a, b):
        if a < b:
            return b + math.log1p(math.exp(a - b))
        return a + math.log1p(math.exp(b - a))

    neg_inf = -1e30
    beams = {(): (0.0, neg_inf)}
    for t in range(T):
        topk = int(min(beam_width, V))
        top_ids = lp[t].argsort()[-topk:][::-1].tolist()
        if blank_id not in top_ids and top_ids:
            top_ids[-1] = blank_id
        new_beams = {}
        for prefix, (p_b, p_nb) in beams.items():
            last = prefix[-1] if prefix else None
            for k in top_ids:
                p = float(lp[t, k])
                if k == blank_id:
                    pb_e, pnb_e = new_beams.get(prefix, (neg_inf, neg_inf))
                    new_beams[prefix] = (lse(lse(pb_e, p_b + p), p_nb + p), pnb_e)
                elif k == last:
                    pb_e, pnb_e = new_beams.get(prefix, (neg_inf, neg_inf))
                    new_beams[prefix] = (pb_e, lse(lse(pnb_e, p_nb + p), p_b + p))
                else:
                    np2 = prefix + (int(k),)
                    pb_e, pnb_e = new_beams.get(np2, (neg_inf, neg_inf))
                    new_beams[np2] = (pb_e, lse(lse(pnb_e, p_b + p), p_nb + p))

        def beam_score(item):
            pf, (pb, pnb) = item
            return lse(pb, pnb) - float(len_penalty) * len(pf)
        beams = dict(sorted(new_beams.items(), key=beam_score, reverse=True)[:beam_width])

    best = max(beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]) - float(len_penalty) * len(kv[0]))[0]
    return list(best)


def ids_to_tokens(ids, idx2token):
    return [idx2token[i] for i in ids]


def build_pinyin_dataset(list_path, token2idx):
    data = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            path, label = line.strip().split("\t")
            if not is_pinyin_label(label):
                continue
            tokens = tokenize_pinyin_syllables(label)
            y_ids = [token2idx[t] for t in tokens if t in token2idx]
            if len(y_ids) == 0:
                continue
            data.append((path, np.array(y_ids, dtype=np.int32)))
    return data


def collate_batch(batch, input_dim):
    xs, y_ids_list, x_lens, y_lens = [], [], [], []
    max_x = 0
    for path, y_ids in batch:
        x = np.load(path).astype(np.float32)
        x = (x - x.mean()) / (x.std() + 1e-5)
        xs.append(x)
        y_ids_list.append(y_ids)
        x_lens.append(x.shape[0])
        y_lens.append(len(y_ids))
        max_x = max(max_x, x.shape[0])

    bsz = len(batch)
    x_pad = np.zeros((bsz, max_x, input_dim), dtype=np.float32)
    for i, x in enumerate(xs):
        x_pad[i, :x.shape[0]] = x

    max_y = max(y_lens)
    targets_pad = np.zeros((bsz, max_y), dtype=np.int32)
    for i, y_ids in enumerate(y_ids_list):
        targets_pad[i, :len(y_ids)] = y_ids

    return x_pad, targets_pad, np.array(x_lens, np.int32), np.array(y_lens, np.int32)


class TrainOneStepWithClip(nn.TrainOneStepCell):
    def __init__(self, network, optimizer, max_grad_norm=5.0):
        super().__init__(network, optimizer)
        self.max_grad_norm = ms.Tensor(max_grad_norm, ms.float32)

    def construct(self, *inputs):
        loss = self.network(*inputs)
        sens = ops.fill(loss.dtype, loss.shape, self.sens)
        grads = self.grad(self.network, self.weights)(*inputs, sens)
        grads = ops.clip_by_global_norm(grads, clip_norm=self.max_grad_norm)
        loss = ops.depend(loss, self.optimizer(grads))
        return loss


def main():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")
    random.seed(0)
    np.random.seed(0)
    ms.set_seed(0)

    list_path = os.environ.get("LIST_PATH", "train_list_pinyin.txt")
    if not os.path.exists(list_path):
        list_path = "train_list.txt"

    batch_size  = int(os.environ.get("BATCH_SIZE", "8"))
    epochs      = int(os.environ.get("EPOCHS", "20"))
    lr          = float(os.environ.get("LR", "1e-3"))
    max_samples = int(os.environ.get("TRAIN_SAMPLES", "5000"))
    lstm_hidden = int(os.environ.get("LSTM_HIDDEN", "128"))
    eval_num    = int(os.environ.get("EVAL_NUM", "20"))
    beam_width  = int(os.environ.get("BEAM_WIDTH", "10"))
    beam_len_penalty    = float(os.environ.get("BEAM_LEN_PENALTY", "0.6"))
    beam_safe_fallback  = os.environ.get("BEAM_SAFE_FALLBACK", "1") == "1"
    beam_len_ratio_max  = float(os.environ.get("BEAM_LEN_RATIO_MAX", "2.0"))
    beam_abs_margin     = int(os.environ.get("BEAM_ABS_MARGIN", "20"))
    max_grad_norm       = float(os.environ.get("MAX_GRAD_NORM", "5.0"))

    token2idx, idx2token = build_vocab(list_path)
    vocab_size = len(token2idx) + 1
    print(f"vocab_size: {vocab_size}")

    data = build_pinyin_dataset(list_path, token2idx)
    print(f"pinyin_samples (total): {len(data)}")
    assert len(data) > 0

    input_dim = int(os.environ.get("INPUT_DIM", "0"))
    if input_dim <= 0:
        input_dim = np.load(data[0][0]).shape[-1]
    print(f"input_dim: {input_dim}")

    if max_samples > 0 and len(data) > max_samples:
        random.shuffle(data)
        data = data[:max_samples]
        print(f"[fast-iter] using {max_samples} samples")

    filtered = [(p, y) for p, y in data if np.load(p).shape[-1] == input_dim]
    if len(filtered) < len(data):
        print(f"[filter] dim mismatch: {len(data)} -> {len(filtered)}")
    data = filtered
    print(f"pinyin_samples (used): {len(data)}")

    time_rf = ASRCTCModel.TIME_REDUCE_FACTOR
    net = ASRCTCModel(input_dim=input_dim, vocab_size=vocab_size, lstm_hidden=lstm_hidden)
    ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    opt = nn.Adam(params=net.trainable_params(), learning_rate=lr)

    print(f"time_reduce={time_rf} lr={lr} bs={batch_size} epochs={epochs} clip={max_grad_norm} hidden={lstm_hidden}")

    class CTCWithLoss(nn.Cell):
        def __init__(self, backbone, loss_fn):
            super().__init__()
            self.backbone = backbone
            self.loss_fn = loss_fn
        def construct(self, x, targets, input_lengths, target_lengths):
            log_probs = self.backbone(x)
            log_probs = ops.Transpose()(log_probs, (1, 0, 2))
            return self.loss_fn(log_probs, targets, input_lengths, target_lengths)

    train_net = CTCWithLoss(net, ctc_loss)
    train_step = TrainOneStepWithClip(train_net, opt, max_grad_norm=max_grad_norm)
    train_step.set_train(True)

    for epoch in range(epochs):
        random.shuffle(data)
        total_loss, steps = 0.0, 0
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            if not batch:
                continue
            x_pad, targets_pad, x_lens, y_lens = collate_batch(batch, input_dim)
            input_lengths = np.maximum((x_lens // time_rf).astype(np.int32), 1)
            if int(input_lengths.min()) < int(y_lens.max()):
                continue

            loss = train_step(
                ms.Tensor(x_pad, ms.float32),
                ms.Tensor(targets_pad, ms.int64),
                ms.Tensor(input_lengths, ms.int64),
                ms.Tensor(y_lens, ms.int64),
            )
            total_loss += float(loss.asnumpy())
            steps += 1
            if steps % 50 == 1:
                print(f"  epoch {epoch+1}/{epochs} step {steps} loss {float(loss.asnumpy()):.4f}")

        avg = total_loss / max(1, steps)
        print(f"[epoch {epoch+1}/{epochs}] avg_loss={avg:.4f} steps={steps}")

    # eval
    net.set_train(False)
    total_wer_g, total_wer_b, count = 0.0, 0.0, 0
    samples = random.sample(data, min(eval_num, len(data)))
    for idx, (path, y_ids) in enumerate(samples):
        x = np.load(path).astype(np.float32)
        x = (x - x.mean()) / (x.std() + 1e-5)
        il = max(1, x.shape[0] // time_rf)
        x_pad = np.zeros((1, x.shape[0], input_dim), np.float32)
        x_pad[0] = x
        lp = net(ms.Tensor(x_pad, ms.float32))[0][:il].asnumpy()

        pred_ids = greedy_decode_ids(lp)
        pred_tok = ids_to_tokens(pred_ids, idx2token)
        true_tok = ids_to_tokens(y_ids.tolist(), idx2token)

        beam_ids = ctc_prefix_beam_search_ids(lp, beam_width=beam_width, len_penalty=beam_len_penalty)
        beam_tok = ids_to_tokens(beam_ids, idx2token)
        if beam_safe_fallback and pred_tok:
            lim = max(int(beam_len_ratio_max * len(pred_tok)), len(pred_tok) + beam_abs_margin)
            if len(beam_tok) > lim:
                beam_tok = list(pred_tok)

        if idx < 5:
            print(f"\n[eval] true({len(true_tok)}): {' '.join(true_tok[:12])}")
            print(f"       pred({len(pred_tok)}): {' '.join(pred_tok[:12])}")
            print(f"       beam({len(beam_tok)}): {' '.join(beam_tok[:12])}")

        den = max(1, len(true_tok))
        total_wer_g += edit_distance_token_list(true_tok, pred_tok) / den
        total_wer_b += edit_distance_token_list(true_tok, beam_tok) / den
        count += 1

    print(f"\nGreedy WER: {total_wer_g / max(1, count):.4f}")
    print(f"Beam   WER: {total_wer_b / max(1, count):.4f}")


if __name__ == "__main__":
    main()

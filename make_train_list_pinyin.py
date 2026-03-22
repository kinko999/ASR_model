import os
import re

from pypinyin import pinyin, Style


def cn_to_pinyin_tone3_tokens(text: str):
    """
    将中文字符串 -> 音节级拼音 token（Tone3：如 ta1 men5）。
    返回形如 ['ta1','men5', ...]
    """
    tokens = []
    for ch in text:
        if ch.isspace():
            continue
        # 跳过常见标点/符号
        if re.match(r"^[\u4e00-\u9fff]$", ch) is None:
            # 只处理汉字；其它字符跳过（如数字/英文/标点）
            continue
        py_candidates = pinyin(ch, style=Style.TONE3, strict=False, heteronym=False)[0]
        # pypinyin: 单字符时返回 List[List[str]]
        py = py_candidates[0].strip() if py_candidates else ""
        if py:
            # 将 ü 的字符保留（utils.py 的正则会匹配 ü/v）
            tokens.append(py)
    return tokens


def is_probably_pinyin_line(label: str) -> bool:
    # 简单判断：是否包含空格，并且 token 以 0-5 结尾（tone）
    label = label.strip()
    if not label:
        return False
    if " " not in label and "\t" not in label:
        return False
    toks = [t for t in re.split(r"\s+", label) if t]
    if not toks:
        return False
    return all(re.match(r"^[A-Za-z\u00fc\u00dc\u0076\u0056:]+[0-5]$", t) for t in toks)


def main():
    input_list = "train_list.txt"
    output_list = "train_list_pinyin.txt"

    if not os.path.exists(input_list):
        raise FileNotFoundError(input_list)

    out_lines = 0
    with open(input_list, "r", encoding="utf-8") as fin, open(output_list, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            path, label = line.split("\t", 1)
            label = label.strip()

            if is_probably_pinyin_line(label):
                fout.write(f"{path}\t{label}\n")
                out_lines += 1
                continue

            tokens = cn_to_pinyin_tone3_tokens(label)
            if len(tokens) == 0:
                # 没办法转就跳过
                continue
            fout.write(f"{path}\t{' '.join(tokens)}\n")
            out_lines += 1

    print("done. wrote lines:", out_lines, "->", output_list)


if __name__ == "__main__":
    main()


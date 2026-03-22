import os
import librosa
import numpy as np
from tqdm import tqdm
import webrtcvad

# ===============================
# 配置
# ===============================
thchs30_path = "/root/autodl-tmp/data_thchs30/data"
stcmds_path = "/root/autodl-tmp/ST-CMDS-20170001_1-OS"

save_dir = "./processed"
os.makedirs(save_dir, exist_ok=True)

MAX_THCHS30 = 200
MAX_STCMDS = 500

vad = webrtcvad.Vad(2)

sample_rate = 16000
frame_length = 0.02
frame_stride = 0.01

frame_length_samples = int(sample_rate * frame_length)
frame_step_samples = int(sample_rate * frame_stride)

data_list = []


# ===============================
# 音频处理函数
# ===============================
def process_audio(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=sample_rate)

        # ❌ 先关掉降噪（加速）
        # import noisereduce as nr
        # audio = nr.reduce_noise(y=audio, sr=sr)

        voiced_audio = []

        for i in range(0, len(audio) - frame_length_samples, frame_step_samples):
            frame = audio[i:i + frame_length_samples]
            frame_bytes = (frame * 32768).astype(np.int16).tobytes()

            if vad.is_speech(frame_bytes, sample_rate):
                voiced_audio.extend(frame)

        voiced_audio = np.array(voiced_audio)

        if len(voiced_audio) == 0:
            return None

        mfcc = librosa.feature.mfcc(
            y=voiced_audio,
            sr=sr,
            n_mfcc=13,
            n_fft=512,
            hop_length=frame_step_samples
        )

        mfcc = mfcc.T  # (T, 13)

        return mfcc

    except Exception as e:
        print(f"处理失败: {file_path}, 错误: {e}")
        return None


# ===============================
# 处理 THCHS30
# ===============================
print("开始处理 THCHS30...")

count = 0
for file in tqdm(os.listdir(thchs30_path)):
    if not file.endswith(".wav"):
        continue

    if count >= MAX_THCHS30:
        break

    wav_path = os.path.join(thchs30_path, file)
    trn_path = wav_path + ".trn"

    if not os.path.exists(trn_path):
        continue

    mfcc = process_audio(wav_path)
    if mfcc is None:
        continue

    with open(trn_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        if len(lines) < 2:
            continue
        label = lines[1].strip()  # 拼音

    save_path = os.path.join(save_dir, file.replace(".wav", ".npy"))
    np.save(save_path, mfcc)

    data_list.append((save_path, label))
    count += 1


# ===============================
# 处理 ST-CMDS
# ===============================
print("开始处理 ST-CMDS...")

count = 0
for file in tqdm(os.listdir(stcmds_path)):
    if not file.endswith(".wav"):
        continue

    if count >= MAX_STCMDS:
        break

    wav_path = os.path.join(stcmds_path, file)
    txt_path = wav_path.replace(".wav", ".txt")

    if not os.path.exists(txt_path):
        continue

    mfcc = process_audio(wav_path)
    if mfcc is None:
        continue

    with open(txt_path, "r", encoding="utf-8") as f:
        label = f.read().strip()

    save_path = os.path.join(save_dir, file.replace(".wav", ".npy"))
    np.save(save_path, mfcc)

    data_list.append((save_path, label))
    count += 1


# ===============================
# 保存索引文件
# ===============================
train_list_path = "./train_list.txt"

with open(train_list_path, "w", encoding="utf-8") as f:
    for path, label in data_list:
        f.write(f"{path}\t{label}\n")

print("\n✅ 处理完成")
print("样本数量:", len(data_list))
print("索引文件:", train_list_path)
print("特征目录:", save_dir)
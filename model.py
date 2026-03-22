import torch
import torch.nn as nn
import torch.nn.functional as F


class ASRConformerModel(nn.Module):
    """
    结构对齐你给的 Keras 版本（2D CNN -> reshape -> 两层 LSTM -> Dense -> softmax/CTC）。
    这里的“CTC”在 train.py 中用 `nn.CTCLoss` 完成，所以本模型输出 log-probabilities。
    """

    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        lstm_hidden: int = 128,
        cnn_channels: int = 32,
        dropout_cnn: float = 0.05,
        dropout_lstm: float = 0.3,
    ):
        super().__init__()

        # Keras: Conv2D(32, 3x3, padding='same', use_bias=False) + BN + relu + Dropout(0.05)
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=cnn_channels,
            kernel_size=(3, 3),
            padding=(1, 1),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(cnn_channels)
        self.act = nn.ReLU()
        self.drop1 = nn.Dropout(dropout_cnn)

        # Keras: MaxPooling2D(pool_size=2, padding='valid') -> 时间维/特征维都减半
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=0)

        # reshape 后进入 LSTM 的特征维度
        # 输入: (B, 1, T, F) -> pool: (B, C, T//2, F//2)
        # reshape: (B, T//2, C*(F//2))
        reduced_feat = input_dim // 2
        lstm_in = cnn_channels * reduced_feat

        # Keras: LSTM(128, return_sequences=True) + Dropout(0.3)
        self.lstm1 = nn.LSTM(input_size=lstm_in, hidden_size=lstm_hidden, batch_first=True, num_layers=1)
        self.drop_lstm1 = nn.Dropout(dropout_lstm)

        # Keras: 第二层 LSTM + Dropout(0.3)
        self.lstm2 = nn.LSTM(input_size=lstm_hidden, hidden_size=lstm_hidden, batch_first=True, num_layers=1)
        self.drop_lstm2 = nn.Dropout(dropout_lstm)

        # Keras: Dense(vocab, use_bias=False) + BN + softmax
        self.fc = nn.Linear(lstm_hidden, vocab_size, bias=False)
        self.bn_out = nn.BatchNorm1d(vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, input_dim)  -> 输出 (B, T//2, vocab_size) 的 log-probabilities
        """
        # 防御：pool 的 kernel=2 要求时间维至少 2，否则会变成 0 长度
        if x.size(1) < 2:
            pad_len = 2 - x.size(1)
            x = F.pad(x, (0, 0, 0, pad_len))  # pad time dimension (T)

        b, t, f = x.shape
        x = x.unsqueeze(1)  # (B, 1, T, F)

        x = self.conv1(x)  # (B, C, T, F)
        x = self.bn1(x)
        x = self.act(x)
        x = self.drop1(x)

        x = self.pool(x)  # (B, C, T//2, F//2)
        x = x.permute(0, 2, 1, 3).contiguous()  # (B, T//2, C, F//2)
        x = x.view(b, x.size(1), -1)  # (B, T//2, C*(F//2))

        x, _ = self.lstm1(x)
        x = self.drop_lstm1(x)

        x, _ = self.lstm2(x)
        x = self.drop_lstm2(x)

        logits = self.fc(x)  # (B, T//2, vocab_size)

        # BatchNorm1d 需要 (N, C) 形式
        logits = logits.view(-1, logits.size(-1))
        logits = self.bn_out(logits)
        logits = logits.view(b, -1, logits.size(-1))

        return F.log_softmax(logits, dim=-1)
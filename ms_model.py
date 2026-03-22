import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops


class ASRCTCModel(nn.Cell):
    """
    MindSpore 端到端 ASR + CTC。

    结构：2 层 CNN → 线性投影 → 2 层 LSTM → Dense → LogSoftmax

    pool1(2,2) 降时间+特征, pool2(1,2) 只降特征
    输入:  (B, T, input_dim)
    输出:  (B, T//2, vocab_size) 的 log-softmax
    """

    TIME_REDUCE_FACTOR = 2

    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        lstm_hidden: int = 128,
        cnn_ch1: int = 32,
        cnn_ch2: int = 64,
        dropout_cnn: float = 0.1,
        dropout_lstm: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.vocab_size = vocab_size

        # CNN Block 1: (B,1,T,F) → (B,ch1,T/2,F/2)
        self.conv1 = nn.Conv2d(1, cnn_ch1, (3, 3), padding=1, pad_mode="pad", has_bias=False)
        self.bn1 = nn.BatchNorm2d(cnn_ch1)

        # CNN Block 2: (B,ch1,T/2,F/2) → (B,ch2,T/2,F/4)
        self.conv2 = nn.Conv2d(cnn_ch1, cnn_ch2, (3, 3), padding=1, pad_mode="pad", has_bias=False)
        self.bn2 = nn.BatchNorm2d(cnn_ch2)

        self.act = nn.ReLU()
        self.drop_cnn = nn.Dropout(p=dropout_cnn)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # 时间/2, 特征/2
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))  # 时间不变, 特征/2

        # Projection: 把 CNN 输出映射到 LSTM 维度
        reduced_feat = max(input_dim // 4, 1)
        conv_out_dim = cnn_ch2 * reduced_feat
        self.proj = nn.Dense(conv_out_dim, lstm_hidden, has_bias=True)
        self.proj_act = nn.ReLU()

        # 2-layer LSTM
        self.lstm1 = nn.LSTM(
            input_size=lstm_hidden, hidden_size=lstm_hidden,
            num_layers=1, has_bias=True, batch_first=True,
            bidirectional=False, dropout=0.0,
        )
        self.drop_lstm1 = nn.Dropout(p=dropout_lstm)

        self.lstm2 = nn.LSTM(
            input_size=lstm_hidden, hidden_size=lstm_hidden,
            num_layers=1, has_bias=True, batch_first=True,
            bidirectional=False, dropout=0.0,
        )
        self.drop_lstm2 = nn.Dropout(p=dropout_lstm)

        # Output head
        self.fc = nn.Dense(lstm_hidden, vocab_size, has_bias=False)
        self.bn_out = nn.BatchNorm1d(vocab_size)
        self.log_softmax = ops.LogSoftmax(axis=-1)

    def construct(self, x):
        b, t, f = x.shape
        x = ops.ExpandDims()(x, 1)  # (B,1,T,F)

        # CNN Block 1 + pool1 → 时间/2, 特征/2
        x = self.pool1(self.drop_cnn(self.act(self.bn1(self.conv1(x)))))
        # CNN Block 2 + pool2 → 时间不变, 特征/2
        x = self.pool2(self.drop_cnn(self.act(self.bn2(self.conv2(x)))))

        # Reshape → (B, T/2, ch2 * F/4)
        x = ops.Transpose()(x, (0, 2, 1, 3))
        x = ops.Reshape()(x, (b, x.shape[1], -1))

        # Project
        x = self.proj_act(self.proj(x))

        # LSTM
        x, _ = self.lstm1(x)
        x = self.drop_lstm1(x)
        x, _ = self.lstm2(x)
        x = self.drop_lstm2(x)

        # Output
        logits = self.fc(x)
        tprime = logits.shape[1]
        logits = ops.Reshape()(logits, (b * tprime, self.vocab_size))
        logits = self.bn_out(logits)
        logits = ops.Reshape()(logits, (b, tprime, self.vocab_size))

        return self.log_softmax(logits)

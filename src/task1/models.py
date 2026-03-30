from __future__ import annotations

import torch
from torch import nn


class VanillaRNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.W_xh = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.W_xh(x_t) + self.W_hh(h_t))


class CustomRNN(nn.Module):
    def __init__(
        self,
        input_vocab_size: int,
        output_vocab_size: int,
        emb_dim: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(input_vocab_size, emb_dim)

        self.layers = nn.ModuleList([
            VanillaRNNCell(emb_dim if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, output_vocab_size)

        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.size()
        emb = self.embedding(x)

        h = [torch.zeros(batch_size, self.hidden_size, device=x.device)
             for _ in range(self.num_layers)]

        logits = []

        for t in range(seq_len):
            input_t = emb[:, t, :]

            for l in range(self.num_layers):
                h[l] = self.layers[l](input_t, h[l])
                input_t = h[l]

                if l < self.num_layers - 1:
                    input_t = self.dropout(input_t)

            logits.append(self.output(input_t).unsqueeze(1))

        return torch.cat(logits, dim=1)


class CustomLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(self, x_t: torch.Tensor, h_t: torch.Tensor, c_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gates = self.W(torch.cat([x_t, h_t], dim=-1))
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_next = f * c_t + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class CustomLSTM(nn.Module):
    def __init__(
        self,
        input_vocab_size: int,
        output_vocab_size: int,
        emb_dim: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(input_vocab_size, emb_dim)

        self.layers = nn.ModuleList([
            CustomLSTMCell(emb_dim if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, output_vocab_size)

        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.size()
        emb = self.embedding(x)

        h = [torch.zeros(batch_size, self.hidden_size, device=x.device)
             for _ in range(self.num_layers)]
        c = [torch.zeros(batch_size, self.hidden_size, device=x.device)
             for _ in range(self.num_layers)]

        logits = []

        for t in range(seq_len):
            input_t = emb[:, t, :]

            for l in range(self.num_layers):
                h[l], c[l] = self.layers[l](input_t, h[l], c[l])
                input_t = h[l]

                if l < self.num_layers - 1:
                    input_t = self.dropout(input_t)

            logits.append(self.output(input_t).unsqueeze(1))

        return torch.cat(logits, dim=1)

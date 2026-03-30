from __future__ import annotations

import torch
from torch import nn

from src.task1.models import CustomLSTMCell


class SSMNextWordModel(nn.Module):
    def __init__(self, vocab_size, emb_dim, state_dim, num_layers):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.state_dim = state_dim

        self.A_params = nn.ParameterList()
        self.B_layers = nn.ModuleList()

        for i in range(num_layers):
            self.A_params.append(nn.Parameter(torch.zeros(state_dim)))
            self.B_layers.append(
                nn.Linear(emb_dim if i == 0 else state_dim, state_dim)
            )

        self.norm = nn.LayerNorm(state_dim)
        self.C = nn.Linear(state_dim, vocab_size)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        batch_size, seq_len = x.shape
        emb = self.dropout(self.embedding(x))

        states = [torch.zeros(batch_size, self.state_dim, device=x.device) for _ in self.A_params]
        a_vals = [torch.sigmoid(a) for a in self.A_params]
        logits = torch.empty(batch_size, seq_len, self.C.out_features, device=x.device)

        for t in range(seq_len):
            inp = emb[:, t, :]

            for i in range(len(self.A_params)):
                next_state = a_vals[i] * states[i] + self.B_layers[i](inp)

                states[i] = next_state
                inp = next_state

            out = self.norm(states[-1])
            logits[:, t, :] = self.C(out)

        return logits


class CustomBiLSTMMLM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.fwd_cell = CustomLSTMCell(emb_dim, hidden_dim)
        self.bwd_cell = CustomLSTMCell(emb_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, vocab_size)
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        emb = self.embedding(x)

        hf = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        cf = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        forward_states = torch.empty(batch_size, seq_len, self.hidden_dim, device=x.device)
        for t in range(seq_len):
            hf, cf = self.fwd_cell(emb[:, t, :], hf, cf)
            forward_states[:, t, :] = hf

        hb = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        cb = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        backward_states = torch.empty(batch_size, seq_len, self.hidden_dim, device=x.device)
        for t in range(seq_len - 1, -1, -1):
            hb, cb = self.bwd_cell(emb[:, t, :], hb, cb)
            backward_states[:, t, :] = hb

        h = torch.cat([forward_states, backward_states], dim=-1)
        return self.head(h)

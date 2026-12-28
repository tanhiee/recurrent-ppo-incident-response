"""GRU recurrent policy for RecurrentPPO (reviewer: isolate the cell type).

Why this exists. The paper's recurrence penalty is measured with a single cell type,
so "LSTM is hard to optimise here" and "recurrence is hard to optimise here" are not
yet distinguishable. A GRU is the cheapest second cell: same interface, same training
loop, one gate fewer, no cell state.

How, with the least new code. sb3-contrib hardcodes ``nn.LSTM`` in
``RecurrentActorCriticPolicy.__init__`` and threads a 2-tuple ``(h, c)`` state
through the rollout buffer, the episode-start resets and ``_process_sequence``.
Rather than fork any of that, ``GRUAsLSTM`` wraps ``nn.GRU`` behind the LSTM
signature: it accepts ``(h, c)``, uses only ``h``, and returns ``(out, (h_new, c))``
with ``c`` passed through untouched. Every shape the rest of sb3-contrib depends on
is unchanged, so the buffers, resets and masking all keep working. The carried ``c``
is dead weight of d floats per env -- the honest trade for not forking the library.

    python gru_policy.py          # self-check, no training needed

Train with it through run.py:

    python run.py train --agent rppo --cell gru --seed 0 --timesteps 500000
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch as th
from torch import nn

from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy


class GRUAsLSTM(nn.Module):
    """``nn.GRU`` behind ``nn.LSTM``'s call signature and state shape.

    The LSTM contract sb3-contrib relies on is
    ``out, (h, c) = cell(x, (h, c))`` with ``h``/``c`` of shape
    ``(num_layers, batch, hidden)``. A GRU has no cell state, so ``c`` is accepted,
    ignored and handed straight back; it is never read, so the recurrence is pure
    GRU. Keeping it preserves every buffer shape downstream.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1,
                 **kwargs) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, **kwargs)
        # attributes sb3-contrib reads off the cell
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x: th.Tensor,
                state: Tuple[th.Tensor, th.Tensor]) -> Tuple[th.Tensor, Tuple[th.Tensor, th.Tensor]]:
        h, c = state
        out, h_new = self.gru(x, h.contiguous())
        return out, (h_new, c)


class GRUActorCriticPolicy(RecurrentActorCriticPolicy):
    """RecurrentPPO policy whose recurrent cell is a GRU instead of an LSTM."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        hidden = self.lstm_output_dim
        layers = self.lstm_actor.num_layers
        in_dim = self.lstm_actor.input_size
        self.lstm_actor = GRUAsLSTM(in_dim, hidden, num_layers=layers)
        if self.lstm_critic is not None:
            self.lstm_critic = GRUAsLSTM(
                self.lstm_critic.input_size, self.lstm_critic.hidden_size,
                num_layers=self.lstm_critic.num_layers)


def demo() -> None:
    """Self-check: the wrapper must behave as a GRU and as an LSTM at once."""
    th.manual_seed(0)
    B, T, I, H, L = 4, 1, 7, 5, 1
    cell = GRUAsLSTM(I, H, num_layers=L)

    x = th.randn(T, B, I)
    h = th.zeros(L, B, H)
    c = th.full((L, B, H), 1.234)          # sentinel: must survive untouched
    out, (h1, c1) = cell(x, (h, c))

    assert out.shape == (T, B, H), out.shape
    assert h1.shape == h.shape and c1.shape == c.shape
    assert th.equal(c1, c), "cell state must be passed through, never modified"
    assert not th.allclose(h1, h), "hidden state must actually advance"

    # determinism: same input and state -> same output
    out2, (h2, _) = cell(x, (h, c))
    assert th.allclose(out, out2) and th.allclose(h1, h2)

    # the recurrence must ignore c entirely (pure GRU)
    _, (h3, _) = cell(x, (h, th.randn_like(c)))
    assert th.allclose(h1, h3), "output changed with c: not a pure GRU"

    # statefulness: feeding h1 back must differ from restarting at h
    _, (h4, _) = cell(x, (h1, c))
    assert not th.allclose(h4, h1)

    # a GRU has 3 gates to the LSTM's 4, so strictly fewer parameters
    n_gru = sum(p.numel() for p in cell.parameters())
    n_lstm = sum(p.numel() for p in nn.LSTM(I, H, num_layers=L).parameters())
    assert n_gru < n_lstm, (n_gru, n_lstm)

    print("[OK] GRUAsLSTM: shapes, pass-through c, determinism, statefulness")
    print("     params: GRU %d vs LSTM %d (%.0f%% of the LSTM)"
          % (n_gru, n_lstm, 100.0 * n_gru / n_lstm))


if __name__ == "__main__":
    demo()

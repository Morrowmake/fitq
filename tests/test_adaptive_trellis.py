# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Selective cyclic search controls and native decoder checks."""
import pytest
import torch

from fitq.format.codes import CODES_20, CodeChoice


def test_adaptive_retries_only_selected_tiles_and_compares_full_error(monkeypatch):
    pm = CodeChoice("fq3", snapshot="2.0").pm
    # Each step repeats one value, so a fake state can represent it exactly.
    source = torch.arange(5 * 64).reshape(5, 64)
    x = source.float().unsqueeze(-1).expand(-1, -1, 4)
    first = source.clone()
    first[0, 32] += 100  # Large interior error, zero seam error.
    first[1, 0] += 4
    first[2, -1] += 3
    first[3:5, 1] += 2  # Stable tie at the selection boundary.
    retry = source[1:4].clone()
    retry[1, 20] += 5  # Better seam but worse overall.
    retry[2, 20] += 2  # Equal overall loss, keep the original.
    calls = []

    def encode(tiles, *, keep):
        assert keep == 32
        calls.append(tiles)
        return first.clone() if len(calls) == 1 else retry.roll(-32, dims=1)

    monkeypatch.setattr(pm, "encode", encode)
    monkeypatch.setattr(pm, "decode", lambda st: st.float().unsqueeze(-1).expand(-1, -1, 4))
    assert torch.equal(pm.encode_adaptive(x, retry_tiles=0, keep=32), first)
    assert len(calls) == 1
    calls.clear()
    result = pm.encode_adaptive(x, retry_tiles=3, keep=32)
    assert len(calls) == 2
    assert torch.equal(calls[1], x[1:4].roll(-32, dims=1))
    expected = first.clone()
    expected[1] = source[1]
    assert torch.equal(result, expected)


def test_adaptive_rejects_invalid_requests_before_encoding():
    x = torch.zeros(2, 64, 4)
    pm = CodeChoice("fq3", snapshot="2.0").pm
    for budget in (-1, 3, True, 1.5):
        with pytest.raises(ValueError, match="retry_tiles"):
            pm.encode_adaptive(x, retry_tiles=budget)
    with pytest.raises(ValueError, match="full tiles"):
        pm.encode_adaptive(x[:, :12], retry_tiles=1)
    with pytest.raises(ValueError, match="starts=1"):
        CodeChoice("fq3", snapshot="2.0", starts=2).pm.encode_adaptive(x, retry_tiles=1)


@pytest.mark.parametrize("name", CODES_20)
def test_adaptive_native_tile_parity(name):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        pytest.skip("requires a native FITQ encoder")
    cc = CodeChoice(name, snapshot="2.0")
    pm = cc.pm
    x = torch.randn(4, 256 // cc.V, cc.V, generator=torch.Generator().manual_seed(43))
    tiles = x.to(device)
    first = pm.encode(tiles, keep=64).cpu()
    result = pm.encode_adaptive(tiles, retry_tiles=2, keep=64)
    assert pm.check_tailbiting(result.cpu())
    assert torch.equal(pm.qbytes(result).cpu(), cc.qbytes_cpu(result.cpu()))
    assert (result.cpu() != first).any(dim=1).sum() <= 2

    def loss(states):
        return (pm.decode(states.cpu()) - x).square().mean(dim=(1, 2))

    assert torch.all(loss(result) <= loss(first) + 1e-7)
    both = CodeChoice(name, snapshot="2.0", starts=2).pm.encode(tiles, keep=64)
    full = pm.encode_adaptive(tiles, retry_tiles=len(x), keep=64)
    torch.testing.assert_close(loss(full), loss(both), rtol=1e-5, atol=1e-7)


def test_weighted_seam_and_full_loss(monkeypatch):
    pm = CodeChoice("fq3", snapshot="2.0").pm
    x = torch.zeros(3, 64, 4)
    first = torch.zeros(3, 64, dtype=torch.long)
    first[:, 0] = torch.tensor([3, 2, 1])
    # Weight the first column of tile 2 heavily. Its retry moves error
    # into the interior, increasing MSE but decreasing weighted loss.
    left = torch.eye(16).repeat(3, 1, 1)
    right = left.clone()
    right[2, 0, 0] = 10
    retry = first[2:].clone()
    retry[0, 0] = 0
    retry[0, 33] = 4
    answers = iter([first, retry.roll(-32, dims=1)])
    monkeypatch.setattr(pm, "encode", lambda *a, **kw: next(answers))
    monkeypatch.setattr(pm, "decode", lambda st: st.float().unsqueeze(-1).expand(-1, -1, 4))
    result = pm.encode_adaptive(x, retry_tiles=1, loss_factors=(left, right))
    assert torch.equal(result, torch.cat([first[:2], retry]))
    for invalid in [(left,), (left, right[:1]), (left.double(), right)]:
        with pytest.raises(ValueError, match="loss_factors"):
            pm.encode_adaptive(x, retry_tiles=1, loss_factors=invalid)


def test_two_sided_adaptive_wavefront_order(monkeypatch):
    from fitq.convert.twosided import ldlq2_multi

    cc = CodeChoice("fq3", snapshot="2.0")
    q = cc.quantizer()
    w = torch.randn(64, 64, generator=torch.Generator().manual_seed(17))
    h = torch.eye(64, dtype=torch.float64)
    ui = torch.diag(torch.linspace(1, 2, 64))
    uo = torch.eye(64)
    uo[0, 1] = 0.5
    seen = []

    def capture(tiles, *, retry_tiles, loss_factors):
        assert retry_tiles == len(tiles) // 4
        seen.append(loss_factors)
        return torch.zeros(len(tiles), 64, dtype=torch.long)

    monkeypatch.setattr(q._pm, "encode_adaptive", capture)
    pin = (torch.zeros(64, dtype=torch.bool), ui)
    spec = (w, h, h, q, "test", pin, uo)
    [(out, states, scales)] = ldlq2_multi([spec], damp=0.01, adaptive_trellis=True)
    assert [len(l) for l, _ in seen] == [1, 2, 3, 4, 3, 2, 1]
    assert states.shape == (4, 4, 64)
    assert torch.isfinite(out).all()
    for step, (left, right) in enumerate(seen):
        for k, row in enumerate(range(max(0, step - 3), min(step + 1, 4))):
            col = step - row
            r = slice(16 * row, 16 * (row + 1))
            c = slice(16 * col, 16 * (col + 1))
            torch.testing.assert_close(left[k], torch.linalg.inv(uo[r, r]).T @ scales[r].diag())
            torch.testing.assert_close(right[k], torch.linalg.inv(ui[c, c]))


def test_weighted_native_matches_both_candidates():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        pytest.skip("requires a native FITQ encoder")
    pm = CodeChoice("fq3", snapshot="2.0").pm
    gen = torch.Generator().manual_seed(91)
    x = torch.randn(8, 64, 4, generator=gen).to(device)
    left, right = (torch.randn(8, 16, 16, generator=gen) for _ in range(2))
    first = pm.encode(x, keep=64)
    second = pm.encode(x.roll(-32, 1), keep=64).roll(32, 1)
    result = pm.encode_adaptive(
        x, keep=64, retry_tiles=len(x), loss_factors=(left.to(device), right.to(device))
    )

    def loss(st):
        residual = (x.cpu() - pm.decode(st.cpu())).view(-1, 16, 16)
        return (left @ residual @ right).square().sum((1, 2))

    assert pm.check_tailbiting(result.cpu())
    torch.testing.assert_close(loss(result), torch.minimum(loss(first), loss(second)), rtol=1e-5, atol=1e-6)

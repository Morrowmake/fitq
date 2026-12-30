import pytest
import torch

from fitq.convert.hout_fast import pack_sym_triu_fast


@pytest.mark.parametrize("n", [768, 1023, 1024, 1025, 1537])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_upper_triangle_bytes(n, dtype):
    src = torch.randn(n, n, generator=torch.Generator().manual_seed(37)).to(dtype)
    if n % 2:
        src = src.T
    src[0, -1] = -0.0
    src[1, 1] = float("nan")
    src[-1, -1] = float("inf")
    src.requires_grad_()
    r, c = torch.triu_indices(n, n)
    expected = src.detach()[r, c].view(torch.uint8)
    packed = pack_sym_triu_fast(src)
    if n < 1024:
        assert src.untyped_storage().resizable() and packed.untyped_storage().resizable()
    assert packed.numel() == n * (n + 1) // 2 > 0
    assert packed.dtype == dtype and packed.device == src.device
    assert packed.stride() == (1,) and not packed.requires_grad
    assert packed.data_ptr() != src.data_ptr()
    assert torch.equal(packed.view(torch.uint8), expected)

    # Flip one bit in the first element after the first row boundary.
    packed.view(torch.uint8)[n * packed.element_size()] ^= 1
    assert not torch.equal(packed.view(torch.uint8), expected)
    assert torch.equal(src.detach()[r, c].view(torch.uint8), expected)


def test_pack_shape_edges():
    assert pack_sym_triu_fast(torch.empty(0, 0)).shape == (0,)
    with pytest.raises(ValueError, match="2-D square"):
        pack_sym_triu_fast(torch.empty(512, 513))

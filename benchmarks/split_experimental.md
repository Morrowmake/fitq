# Experimental Q2 and Q3 split search

This experiment returns unpacked search states. It does not register a file format,
change converter dispatch, or assign code IDs. Q2 and Q3 select the coarse
value function. The independent `bits` argument selects 2 bpw (coarse only)
or 3 bpw (one additional fine bit per lane).

Pass normalized fp32 tiles with shape `[batch, 64, 4]`. The caller supplies
the positive fp32 unit for the chosen value function and bitrate.

```python
from fitq.convert.enc.split_experimental import encode_tiles, decode_states

code = dict(qmode=2, bits=3, unit=0.15669238567352295)
states = encode_tiles(tiles, keep=2048, **code)
reconstruction = decode_states(states, **code)
```

CPU inputs and `reference=True` use the Torch reference. Start with a small
batch because the reference expands 256 candidate bytes per beam entry.
CUDA inputs on SM120 use a lazily compiled extension and require a matching
CUDA toolkit, C++ compiler and Ninja. Set `cuda_baseline=True` to run the
class-list CUDA search on the same inputs. Both CUDA paths retry unresolved tiles with the Torch reference at the
same beam width. The fused LDLQ wrapper raises if its block is unresolved. Beam widths from 1 through 2048 are accepted.

For a single LDLQ block, `fitq.convert.enc._split_ldlq.encode_ldlq_block`
takes fp32 weights and compensation in [16, out] order, positive scales
[out], and the same keyword arguments. The output width must be a multiple
of 16. It returns the reconstructed weights, residual and states. The wrapper
synchronizes to check errors.

Run the tests and compare both CUDA paths from a checkout.

```sh
python -m pytest tests/test_split_experimental.py tests/test_split_ldlq.py
python benchmarks/bench_split_experimental.py --input tiles.pt --qmode 2 --bits 3 --keep 2048
```

Save the normalized tensor with `torch.save(tiles, "tiles.pt")`. Each arm
warms up once before three alternating pairs. The benchmark checks states
and decoded fp32 words after each pair. It times synchronized tile encoding,
including Python dispatch and status checks. Packing, calibration, LDLQ
and full model conversion are outside the timing interval.

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sweep MThreads linear tile/warp/stage configs with compiler auto pipelining."""

import torch
import triton
import triton.testing

import flag_gems
from flag_gems.runtime.backend._mthreads.ops.linear import _linear_kernel

DEVICE = "musa"
if flag_gems.vendor_name != "mthreads":
    raise RuntimeError(f"requires MThreads backend, got {flag_gems.vendor_name}")

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, GROUP_M, X_CG, num_stages)
CONFIGS = [
    (64, 64, 32, 4, 4, True, 1),
    (64, 64, 32, 4, 4, True, 2),
    (64, 64, 32, 4, 4, True, 3),
    (128, 64, 32, 8, 4, True, 2),
    (128, 64, 32, 8, 4, True, 3),
    (128, 128, 32, 8, 4, True, 2),
    (128, 128, 32, 8, 4, True, 3),
    (256, 128, 32, 16, 4, True, 2),
    (256, 128, 32, 16, 4, True, 5),
    (256, 256, 64, 16, 4, True, 3),
    (256, 128, 32, 4, 4, True, 5),
    (256, 256, 64, 4, 4, True, 3),
]
SHAPES = [(4096, 4096, 4096), (2048, 2048, 2048)]
DTYPES = (torch.bfloat16, torch.float16)


def _launch(x, w, b, y, cfg):
    bm, bn, bk, nw, gm, xcg, ns = cfg
    M, K = x.shape
    N = w.shape[0]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _linear_kernel[grid](
        x,
        w,
        b,
        y,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=gm,
        EVEN_M=(M % bm == 0),
        EVEN_N=(N % bn == 0),
        EVEN_K=(K % bk == 0),
        FP32_INPUT=False,
        USE_TF32=False,
        X_CG=xcg,
        num_warps=nw,
        num_stages=ns,
    )


def main():
    check_shape = (512, 512, 512)
    x_c = torch.randn(
        check_shape[0], check_shape[2], device=DEVICE, dtype=torch.bfloat16
    )
    w_c = torch.randn(
        check_shape[1], check_shape[2], device=DEVICE, dtype=torch.bfloat16
    )
    b_c = torch.randn(check_shape[1], device=DEVICE, dtype=torch.bfloat16)
    ref_c = torch.nn.functional.linear(x_c, w_c, b_c)
    y_c = torch.empty_like(ref_c)
    max_diff = {}
    for cfg in CONFIGS:
        try:
            _launch(x_c, w_c, b_c, y_c, cfg)
            torch.musa.synchronize()
            max_diff[cfg] = (y_c.float() - ref_c.float()).abs().max().item()
        except Exception as exc:  # noqa: BLE001
            max_diff[cfg] = f"FAIL: {type(exc).__name__}: {exc}"
    print(f"correctness shape={check_shape} dtype=bfloat16")
    for cfg in CONFIGS:
        print(f"  cfg={cfg}: maxdiff={max_diff[cfg]}")

    for dtype in DTYPES:
        for M, N, K in SHAPES:
            x = torch.randn(M, K, device=DEVICE, dtype=dtype)
            w = torch.randn(N, K, device=DEVICE, dtype=dtype)
            b = torch.randn(N, device=DEVICE, dtype=dtype)
            y = torch.empty(M, N, device=DEVICE, dtype=dtype)
            torch_ms = triton.testing.do_bench(
                lambda: torch.nn.functional.linear(x, w, b),
                warmup=100,
                rep=200,
            )
            flops = 2 * M * N * K
            print(
                f"\ndtype={dtype} M={M} N={N} K={K} "
                f"torch={torch_ms:.4f}ms ({flops / torch_ms / 1e9:.1f} TFLOPS)"
            )
            for cfg in CONFIGS:
                try:
                    _launch(x, w, b, y, cfg)
                    torch.musa.synchronize()
                    ms = triton.testing.do_bench(
                        lambda cfg=cfg: _launch(x, w, b, y, cfg),
                        warmup=100,
                        rep=200,
                    )
                    print(
                        f"  bm={cfg[0]:3d} bn={cfg[1]:3d} bk={cfg[2]:2d} "
                        f"nw={cfg[3]:2d} ns={cfg[6]} -> {ms:.4f}ms "
                        f"({flops / ms / 1e9:.1f} TFLOPS, "
                        f"{torch_ms / ms:.3f}x) maxdiff={max_diff[cfg]}"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  cfg={cfg} FAIL: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()

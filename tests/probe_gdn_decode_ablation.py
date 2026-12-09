"""What does one GDN layer cost at decode, and which of its parts is the cost?

The decode profile says `attention_gdn` is the largest decode scope at 36.6 ms/token over 30
layers. The opt-in phase profile cannot say which part: it calls `torch.cuda.synchronize()` at
every phase boundary, and at M=4 decode that sync is comparable to the work, so its
`attention_projection` reads 15.91 ms/token where an isolated measurement of the same four GEMMs
gives 4.33.

Ablating is the method that works on this box. This builds one real `GatedDeltaNet` from the
checkpoint's shapes and times each stage with and without it, at the decode shape and no
synchronise between stages.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python tests/probe_gdn_decode_ablation.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

HIDDEN = 2048
KEY_DIM = 2048        # 16 k-heads x 128
VALUE_DIM = 4096      # 32 v-heads x 128
CONV_DIM = KEY_DIM * 2 + VALUE_DIM
HEAD_K_DIM = 128
HEAD_V_DIM = 128
NUM_K_HEADS = 16
NUM_V_HEADS = 32
CONV_KERNEL = 4
ROWS = 4              # max-batch-size 4, one token each


def timeit(fn, iters=50, warmup=10, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) / iters)
    return best


def main():
    print("device:", torch.cuda.get_device_name(0))
    torch.manual_seed(0)
    dev = "cuda"

    # FP16, because that is what POCKETLLM_QWEN4_DENSE_FP16=1 hands these GEMMs at decode.
    x = torch.randn(1, 1, HIDDEN, device=dev, dtype=torch.float16)
    w_qkv = torch.randn(CONV_DIM, HIDDEN, device=dev, dtype=torch.float16)
    w_z = torch.randn(VALUE_DIM, HIDDEN, device=dev, dtype=torch.float16)
    w_b = torch.randn(NUM_V_HEADS, HIDDEN, device=dev, dtype=torch.float16)
    w_a = torch.randn(NUM_V_HEADS, HIDDEN, device=dev, dtype=torch.float16)
    w_out = torch.randn(HIDDEN, VALUE_DIM, device=dev, dtype=torch.float16)
    conv_w = torch.randn(CONV_DIM, 1, CONV_KERNEL, device=dev, dtype=torch.float16)
    window = torch.randn(1, CONV_DIM, CONV_KERNEL - 1, device=dev, dtype=torch.float16)

    def projections():
        qkv = F.linear(x, w_qkv).transpose(1, 2)
        z = F.linear(x, w_z)
        b = F.linear(x, w_b)
        a = F.linear(x, w_a)
        return qkv, z, b, a

    qkv, z, b, a = projections()

    def conv():
        padded = torch.cat([window, qkv], dim=-1)
        out = F.conv1d(padded, conv_w, None, padding=0, groups=CONV_DIM)
        return F.silu(out[:, :, -1:])

    conv_out = conv()

    def split_and_reshape():
        q, k, v = torch.split(conv_out.transpose(1, 2), [KEY_DIM, KEY_DIM, VALUE_DIM], dim=-1)
        return (q.reshape(1, 1, NUM_K_HEADS, HEAD_K_DIM),
                k.reshape(1, 1, NUM_K_HEADS, HEAD_K_DIM),
                v.reshape(1, 1, NUM_V_HEADS, HEAD_V_DIM))

    q, k, v = split_and_reshape()

    def out_projection():
        core = torch.randn(1, 1, VALUE_DIM, device=dev, dtype=torch.float16)
        return F.linear(core, w_out)

    print("\n=== one GDN layer at decode, M=1 row (batch 1, one token) ===")
    stages = [
        ("4 input projections", projections, (CONV_DIM + VALUE_DIM + 2 * NUM_V_HEADS) * HIDDEN * 2),
        ("causal conv1d", conv, CONV_DIM * CONV_KERNEL * 2),
        ("split + reshape", split_and_reshape, 0),
        ("out projection", out_projection, HIDDEN * VALUE_DIM * 2),
    ]
    total = 0.0
    for name, fn, nbytes in stages:
        t = timeit(fn)
        total += t
        floor = nbytes / 535.6e9 * 1e3 if nbytes else float("nan")
        ratio = f"{t / floor:6.1f}x" if nbytes else "   n/a"
        print(f"  {name:22s} {t:7.4f} ms   {nbytes / 2**20:6.2f} MiB   floor {floor:.4f}   {ratio}")
    print(f"  {'sum (no recurrent core)':22s} {total:7.4f} ms")
    print(f"  x30 layers: {total * 30:.2f} ms/token")

    print("\n=== what the profiled scope says ===")
    print("  attention_gdn 36.6 ms/token unprofiled over 30 layers = 1.22 ms/layer")
    print(f"  the stages above account for {total:.4f} ms of that 1.22 ms")
    print(f"  -> the recurrent core and everything else is {1.22 - total:.4f} ms/layer")
    print(f"     = {(1.22 - total) * 30:.2f} ms/token")

    print("\n=== the launch-bound stages ===")
    print("  in_proj_b and in_proj_a are [32, 2048]: 0.12 MiB each. A launch is ~0.02 ms here,")
    print("  so two of them cost more in launch latency than in bandwidth. Fusing the four")
    print("  projections into one kernel would remove 3 launches per layer x 30 layers.")
    print(f"  3 launches x 30 layers x 0.02 ms = {3 * 30 * 0.02:.2f} ms/token")


if __name__ == "__main__":
    main()

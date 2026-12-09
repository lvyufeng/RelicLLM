"""Untimed 2×2 state/decoder interventions for append-only, single-lane Qwen4 TP iteration.

Only use trusted state files produced by this probe. There is no sampler replacement.
"""
from __future__ import annotations
import hashlib
import json
import torch


def demand(ok, msg):
    if not ok:
        raise ValueError(msg)


def owned(t):
    return t.detach().to(device='cpu', copy=True).contiguous()


def equal_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def finite(t):
    return not t.is_floating_point() or torch.isfinite(t).all().item()


def read_native(c):
    n = c.length
    demand(0 < n < c.iteration_limit and c.cos is None and c.sin is None, 'expected live text-iteration cache with shared RoPE')
    layers = []
    for l in c.layers:
        demand(l is not None and getattr(l, 'state_slots', None) is None and getattr(l, 'state_log', None) is None, 'no PP, graphs, or verify states')
        if hasattr(l, '_index_pages'):
            demand(l.length == n and l.capacity == c.iteration_limit and not l.released, 'QSA limits')
            source = l._device_kv if getattr(l, 'gpu_only', False) else l._host_kv
            demand(source is not None and source.dtype in (torch.uint8, torch.bfloat16), 'unsupported QSA storage')
            kv=owned(source[:n]); demand(kv.shape==(n,2,l.num_kv_heads,l.head_dim), 'KV geometry')
            if source is l._host_kv and l._device_kv is not None:
                shadow=owned(l._device_kv[:n]); demand(shadow.shape == kv.shape, 'partial shadow not supported')
                deq=shadow.view(torch.float8_e4m3fn).bfloat16() if shadow.dtype==torch.uint8 else shadow
                demand(equal_bits(deq,kv), 'host/device KV mismatch')
            groups=n//l.ratio
            ks=[owned(t[:min(t.shape[0], groups-i*l.index_tile_groups)]) for i,t in enumerate(l._index_pages)]
            ix=torch.cat(ks) if ks else torch.empty(0,l.index_head_dim,dtype=l.dtype)
            demand(ix.shape == (groups,l.index_head_dim), 'pooled index bounds')
            tail=owned(l._raw_tail) if l._raw_tail is not None else torch.empty(0,l.index_head_dim,dtype=l.dtype)
            demand(tail.shape == (n%l.ratio,l.index_head_dim), 'raw index tail bounds')
            layers.append(dict(kind='qsa',kv=kv,index=ix,tail=tail,ratio=l.ratio))
        else:
            demand(l.initialized and l.recurrent_state.dtype==torch.float32,'GDN state was not initialized')
            layers.append(dict(kind='gdn',conv=owned(l.conv_state),rec=owned(l.recurrent_state)))
    return dict(n=n,capacity=c.iteration_limit,history=owned(c.ple_token_history),
                ple={i:owned(s.conv_state) for i,s in c.ple_states.items()},layers=layers)


def canonicalize(x, *, native_fp16=False):
    """Build FP8 (KV), BF16∩FP16 (conv/index/PLE), exact FP32 (recurrent) common values.

    For the intersection first round to BF16, then FP16, then verify both can hold
    the result exactly. Refuse overflows/NaNs; never interpret an E4M3 NaN as ±480.
    Report every changed scalar; this is not a lossless relabeling of native states.
    """
    stats={}
    def record(name, raw, new):
        demand(finite(raw) and finite(new),f'nonfinite {name}')
        # Count changes in signed-zero bits as well as scalar values. All raw inputs fit FP32 exactly.
        prev=raw.float().contiguous().view(torch.int32); now=new.float().contiguous().view(torch.int32)
        tot=stats.setdefault(name,[0,0]);tot[0]+=(prev!=now).sum().item();tot[1]+=prev.numel()
    def common(t, name):
        demand(t.dtype in (torch.float16,torch.bfloat16), f'not model precision: {name}')
        if native_fp16:
            demand(t.dtype==torch.float16, 'lossless protocol requires FP16 value storage');record(name,t,t);return t
        v=t.bfloat16().half(); demand(equal_bits(v,v.bfloat16().half()), f'not exactly BF16 representable: {name}');record(name,t,v);return v
    layers=[]
    for a in x['layers']:
        if a['kind']=='qsa':
            t=a['kv']; codes=t if t.dtype==torch.uint8 else t.float().clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8)
            raw=t.view(torch.float8_e4m3fn).float() if t.dtype==torch.uint8 else t.float(); dq=codes.view(torch.float8_e4m3fn).float(); record('kv',raw,dq)
            layers.append(dict(kind='qsa',kv=codes,index=common(a['index'],'index'),tail=common(a['tail'],'tail'),ratio=a['ratio']))
        else:
            demand(finite(a['rec']) and a['rec'].dtype==torch.float32, 'nonfinite or rounded recurrence')
            layers.append(dict(kind='gdn',conv=common(a['conv'],'gdn_conv'),rec=a['rec']))
    return dict(n=x['n'],capacity=x['capacity'],history=x['history'],layers=layers,protocol='native_fp16_fp8' if native_fp16 else 'common_bf16_fp16_fp8',
                ple={i:common(t,'ple') for i,t in x['ple'].items()}),stats


def state_hash(x):
    h=hashlib.sha256()
    def visit(a):
        if isinstance(a,torch.Tensor):
            h.update(repr((str(a.dtype),tuple(a.shape))).encode());h.update(memoryview(a.contiguous().view(torch.uint8).numpy().reshape(-1)))
        elif isinstance(a,dict):
            for k in sorted(a):h.update(repr(k).encode());visit(a[k])
        elif isinstance(a,list):
            for e in a:visit(e)
        else:h.update(repr(a).encode())
    visit(x);return h.hexdigest()


def restore(c,x):
    """Load a fresh destination cache, not overwritten live pages; match logical state on readback."""
    n=x['n']; limit=x['capacity']; demand(c.length==0 and c.iteration_limit==limit and len(c.layers)==len(x['layers']), 'destination mismatch')
    def exact_copy(dest,src):
        demand(src.shape==dest.shape,'shape mismatch'); dest.copy_(src)
        demand(equal_bits(owned(dest).to(src.dtype),src), 'lossy copy into destination')
    for l,a in zip(c.layers,x['layers'],strict=True):
        if a['kind']=='gdn':
            demand(hasattr(l,'conv_state') and not l.initialized,'GDN layout')
            exact_copy(l.conv_state,a['conv']);exact_copy(l.recurrent_state,a['rec']);l.initialized=True
            continue
        demand(l.length==0 and l.capacity==limit and l.ratio==a['ratio'] and not l._index_pages and l._device_kv is None and l._host_kv is None, 'nonfresh QSA')
        codes=a['kv']; demand(codes.dtype==torch.uint8 and codes.shape==(n,2,l.num_kv_heads,l.head_dim),'KV layout')
        use_gpu = getattr(l,'_try_gpu_only',False)
        if use_gpu:
            demand(l._reserve_full_device_kv(), 'GPU-only reserve failed');exact_copy(l._device_kv[:n],codes)
        else:
            vals=codes.view(torch.float8_e4m3fn).bfloat16();exact_copy(l._host_arena()[:n],vals)
            l._reserve_device_rows(n)
            if l._device_kv is not None:
                exact_copy(l._device_kv[:n],codes if l._device_kv.dtype==torch.uint8 else vals)
        ix=a['index']; demand(ix.shape==(n//l.ratio,l.index_head_dim),'index geometry')
        for i in range(0,ix.shape[0],l.index_tile_groups):
            page=torch.empty((min(l.index_tile_groups,limit//l.ratio-i),l.index_head_dim),device=l.device,dtype=l.dtype)
            src=ix[i:i+l.index_tile_groups];exact_copy(page[:len(src)],src);l._index_pages.append(page)
        tail=a['tail'];demand(tail.shape==(n%l.ratio,l.index_head_dim),'tail geometry')
        if tail.numel():l._raw_tail=tail.to(device=l.device,dtype=l.dtype,copy=True)
        l._length=n
    demand(set(x['ple'])==set(c.ple_states),'PLE layers')
    for i,t in x['ple'].items():exact_copy(c.ple_states[i].conv_state,t)
    exact_copy(c.ple_token_history,x['history']);c.length=n
    demand(x['protocol'] in ('native_fp16_fp8','common_bf16_fp16_fp8'),'unsupported protocol')
    reread,stats=canonicalize(read_native(c),native_fp16=(x['protocol']=='native_fp16_fp8'));demand(state_hash(x)==state_hash(reread) and not any(v[0] for v in stats.values()), 'readback disagrees with common state')
    return c

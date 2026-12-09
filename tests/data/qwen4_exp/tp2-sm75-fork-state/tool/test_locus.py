from pathlib import Path
from types import SimpleNamespace
import importlib.util, json, os
import pytest, torch
from cross_state import canonicalize,restore,read_native,state_hash,equal_bits
from locus import prepare,summarize

ROOT=Path.cwd()
sp=importlib.util.spec_from_file_location('fixture',ROOT/'tests/test_qwen4_iteration_model.py'); fx=importlib.util.module_from_spec(sp);sp.loader.exec_module(fx)
from relicllm.models.qwen4_exp.builder import build_from_state_dict

@pytest.fixture
def plan():return prepare(SimpleNamespace(bundle=ROOT/'tests/data/qwen4_exp/tp2-sm75-prefill-1to1',a='base',b='resident-both-ar',sample=2))[0]

def test_archive_fork(plan):
    assert plan['common']==[220,16,15,15] and plan['first_differing_id_1based']==5
    assert [x['cache_length'] for x in plan['cuts']]==[4096,4099]
    assert list(plan['expected_at_fork'].values())==[4,15]

@pytest.mark.parametrize('cut',[0,3])
@torch.inference_mode()
def test_two_precision_model_state_transfer(cut,monkeypatch):
    # Real miniature GDN+QSA+PLE network; use independent model/weight + state owners.
    monkeypatch.setenv('POCKETLLM_QWEN4_GDN_CUDA','0');monkeypatch.setenv('POCKETLLM_QWEN4_QSA_CUDA','0')
    cfg=fx._config();weights=fx._weights(cfg);a=build_from_state_dict(cfg,weights,dtype=torch.bfloat16);b=build_from_state_dict(cfg,weights,dtype=torch.float16)
    h=torch.tensor([[1,2,3,4,5,6,7,8]]);common=[9,10,11,12];limit=32
    for source in (a,b):
        c=source.make_cache(1,limit,tiered=True);source.forward_iteration([h],[c],[True]);
        for tok in common[:cut]:source.forward_iteration([torch.tensor([[tok]])],[c],[True]);
        x,changes=canonicalize(read_native(c)); assert x['n']==8+cut and changes['kv'][0]>0
        assert x['layers'][1]['tail'].shape[0]==cut
        for dest in (a,b):
            digest=state_hash(x); restored=restore(dest.make_cache(1,limit,tiered=True),x); second=restore(dest.make_cache(1,limit,tiered=True),x)
            assert digest==state_hash(x)
            for t in common[cut:]:
                ids=torch.tensor([[t]]);logits=dest.forward_iteration([ids],[restored],[True]);lg=dest.forward_iteration([ids],[second],[True]);assert equal_bits(lg,logits)
            assert restored.length==12 and equal_bits(restored.ple_token_history,torch.tensor([common[-(cfg.ngram_size-1):]]))

@torch.inference_mode()
def test_resident_raw_codes_restored_and_appended(monkeypatch):
    from relicllm.models.qwen4_exp import tiered_qsa as tq
    cfg=fx._config();m=build_from_state_dict(cfg,fx._weights(cfg),dtype=torch.float16)
    inp=torch.tensor([[1,2,3,4,5,6,7]]);c=m.make_cache(1,32,tiered=True);m.forward_iteration([inp],[c],[True]);x,_=canonicalize(read_native(c))
    dest=m.make_cache(1,32,tiered=True);q=dest.layers[1];q._try_gpu_only=True;q._fp8_kv=True;q._device_kv_dtype=torch.uint8  # CPU storage simulates GPU allocation, real owner methods.
    restore(dest,x);assert q.gpu_only and q._host_kv is None and torch.equal(q._device_kv[:7],x['layers'][1]['kv'])
    e,_=canonicalize(read_native(dest));assert state_hash(e)==state_hash(x)
    assert q._index_pages[0].shape[0]==8 and q._raw_tail.shape==(3,cfg.indexer_head_dim)
    q.append(torch.zeros(1,cfg.num_key_value_heads,1,cfg.head_dim,dtype=q.dtype),torch.ones(1,cfg.num_key_value_heads,1,cfg.head_dim,dtype=q.dtype),torch.zeros(1,1,cfg.indexer_head_dim,dtype=q.dtype),past_len=7,pool_keys=lambda g,starts:g.mean(2))
    assert q.length==8 and q.complete_groups==2 and q._raw_tail is None

@torch.inference_mode()
def test_fp16_control_loses_no_native_information():
    cfg=fx._config();m=build_from_state_dict(cfg,fx._weights(cfg),dtype=torch.float16);c=m.make_cache(1,32,tiered=True);m.forward_iteration([torch.arange(7).reshape(1,7)],[c],[True]);native=read_native(c)
    mat=native['layers'][1]['kv'].float().clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8);native['layers'][1]['kv']=mat
    native['layers'][0]['conv'].flatten()[0]=torch.tensor(1.0009765625).half()  # not BF16-exact
    x,s=canonicalize(native,native_fp16=True);assert not any(v[0] for v in s.values())
    assert x['layers'][0]['conv'].flatten()[0].item()==1.0009765625
    cc=m.make_cache(1,32,tiered=True);q=cc.layers[1];q._try_gpu_only=q._fp8_kv=True;q._device_kv_dtype=torch.uint8
    restore(cc,x);equal,_=canonicalize(read_native(cc),native_fp16=True);assert state_hash(equal)==state_hash(x)

@pytest.mark.parametrize('bad', ['nonfinite','overflow','length','geometry'])
@torch.inference_mode()
def test_malformed_state_stops(bad):
    cfg=fx._config();m=build_from_state_dict(cfg,fx._weights(cfg),dtype=torch.bfloat16);c=m.make_cache(1,32,tiered=True);m.forward_iteration([torch.arange(8).reshape(1,8)],[c],[True]);raw=read_native(c)
    with pytest.raises(ValueError):
        if bad=='nonfinite':raw['layers'][1]['kv'].flatten()[0]=float('nan')
        if bad=='overflow':raw['layers'][0]['conv'].flatten()[0]=1e30
        if bad=='length':raw['n']+=1
        if bad=='geometry':raw['layers'][1]['index']=torch.empty(0,4,dtype=torch.bfloat16)
        x,_=canonicalize(raw);restore(m.make_cache(1,32,tiered=True),x)

@pytest.mark.parametrize('mode',['state','decode','interact','lost-diagonal','early-fork'])
def test_factorial_report_rejects_failed_gates(plan,tmp_path,mode):
    a,b=plan['arms'];e=plan['expected_at_fork'];expected={}
    for decoder in (a,b):
        rows=[]
        for cut in (0,3):
            for src in (a,b):
                v=e[src] if mode in ('state','lost-diagonal','early-fork') else e[decoder] if mode=='decode' else (4 if src==a and decoder==a else 15)
                if mode=='lost-diagonal' and decoder==src: v=15
                early=mode=='early-fork' and src==b and decoder==a and cut==0
                out=plan['common'][cut+1:]+[v] if not early else [1]
                rows.append(dict(origin=src,cut=cut,picks=out,common_history_reproduced=not early,pick_at_fork=v if not early else None,projection_sha256=f'x-{src}-{cut}'))
        for r in range(2):(tmp_path/f's2.replay.{decoder}.rank{r}.json').write_text(json.dumps(dict(plan=plan,decoder=decoder,native=plan['common']+[e[decoder]],rows=rows)))
    mat=summarize(tmp_path,plan)['results'][0];assert mat['interpret']==(mode not in ('lost-diagonal','early-fork'))
    if mode=='state':assert not any(mat['changes_when_only_decoder_swapped']) and all(mat['changes_when_only_state_swapped'])
    if mode=='decode':assert all(mat['changes_when_only_decoder_swapped']) and not any(mat['changes_when_only_state_swapped'])
    if mode=='interact':assert mat['changes_when_only_decoder_swapped']==[True,False] and mat['changes_when_only_state_swapped']==[True,False]

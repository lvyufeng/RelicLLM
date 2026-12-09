"""Plan with archived IDs; capture or replay with one isolated model loaded per torchrun.

No scoring hook, altered sampler, server, timing or post-divergence predictions.
"""
import argparse, hashlib, json, os, random
from pathlib import Path
import torch
from cross_state import canonicalize, demand, read_native, restore, state_hash


def sha(x):return hashlib.sha256(json.dumps(x).encode()).hexdigest()

def cohort(bundle,arm):
    m=json.loads((bundle/'manifest.json').read_text()); name='4k128-'+arm
    p=bundle/'benches'/(name+'.json'); demand(hashlib.sha256(p.read_bytes()).hexdigest()==m['files_sha256'][f'benches/{name}.json'],'bad bench checksum')
    return json.loads(p.read_bytes()),m['4k128_runs'][name],m

def prepare(args):
    b=args.bundle; a,sa,_=cohort(b,args.a);c,sb,m=cohort(b,args.b)
    assert m['workload']['4k128']==dict(seed=327166,warmups=1,timed=3,completion_tokens=128,stream=True,measurement='seconds to first generated token ID')
    rng=random.Random(m['workload']['4k128']['seed']); prompts=[[rng.randrange(1000,200000) for _ in range(4096)] for _ in range(4)]
    i=args.sample-1
    for rows in (a,c):
        assert len(rows)==3
        for r,p in zip(rows,prompts[1:],strict=True):
            assert r['prompt_sha256']==sha(p) and r['cached_tokens']==0 and r['prompt_tokens']==4096 and len(r['output_ids'])==128
    path_a,path_b=a[i]['output_ids'],c[i]['output_ids'];k=next((j for j,(x,y) in enumerate(zip(path_a,path_b,strict=True)) if x!=y),None)
    if k is None or k==0:raise ValueError('need an observed disagreement following an observed common generated prefix')
    history=path_a[:k]; cuts=sorted({0,k-1}); known={args.a:path_a[k],args.b:path_b[k]}
    lossless=all(sp['activation_dtype']=='float16' and sp.get('kv_cache_dtype_flag')=='fp8' for sp in (sa,sb))
    plan=dict(state_protocol='native_fp16_fp8' if lossless else 'common_bf16_fp16_fp8',arms=[args.a,args.b],sample=args.sample,prompt_sha256=sha(prompts[args.sample]),prompt_len=4096,rank_world=2,
              model_revision=m['model']['revision'],tokenizer_revision=m['tokenizer']['relicllm_revision'],common=history,first_differing_id_1based=k+1,
              expected_at_fork=known,cuts=[{'number_of_decode_inputs_already_consumed':cut,'cache_length':4096+cut,'feed':history[cut:]} for cut in cuts],
              explanation='Cut 0: change prompt-derived state at fixed decoder or change decoder at fixed prompt-derived state. Last cut: swap only the final one-token decode at the same incoming state. Canonicalization changes representable states; same-source controls must pass.')
    return plan,prompts,known


def json_new(p,data):
    with p.open('x') as f:json.dump(data,f,indent=2);f.write('\n')

def statefile(root,arm,sample,rank,cut):return root/f's{sample}.{arm}.after{cut}.rank{rank}.pt'

def telemetry(path,src,expected,projected,ok):return {'origin':src,'observations':path,'expected_native':expected,'projected_control':projected,'usable':ok}

@torch.inference_mode()
def execute(args,plan,prompts):
    from relicllm.models.qwen4_exp.runtime import init_distributed,load_model,next_token_from_logits
    import torch.distributed as dist
    arm=args.arm; demand(arm in plan['arms'],'arm required'); rows,spec,manifest=cohort(args.bundle,arm); expected=plan['expected_at_fork'][arm]; h=plan['common']; s=args.sample
    assert spec['engine']=='relicllm' and not spec['trace'] and spec['activation_dtype'] in ('bfloat16','float16')
    keeper=manifest['relicllm']['env_for_all_runs']; cuda_ids=os.environ.get('CUDA_VISIBLE_DEVICES'); demand(os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and cuda_ids=='2,3','caller must externally lock and select the exact NVLink pair')
    # Match launch env rather than guessing different decode paths. Required settings that
    # the runner exports apply to both torchrun workers; no silent changes to the runtime.
    controls={**keeper,**spec['environment_overrides']}
    for key,val in controls.items():
        if key.startswith('POCKETLLM_'):demand(os.environ.get(key,'0')==str(val),f'manifest mismatch: {key}={os.environ.get(key)}; expected {val}')
    known_keys={k for sp in manifest['4k128_runs'].values() for k in sp.get('environment_overrides',{}) if k.startswith('POCKETLLM_')}
    for key in known_keys-set(controls):demand(os.environ.get(key,'0') in ('0',''),f'unexpected option {key}')
    for key in spec.get('environment_unset',[]):demand(key not in os.environ,f'requires {key} unset')
    if src:=args.checkpoint:
        demand(Path(src).name==manifest['model']['snapshot_name'], 'use the pinned checkpoint snapshot, not an unverified alias')
    assert os.environ.get('WORLD_SIZE')=='2' and torch.cuda.is_available()
    assert os.environ.get('POCKETLLM_QWEN4_ARGMAX_EXCHANGE','0') in ('0','')
    ctx=init_distributed(); assert ctx.pp_size==1 and ctx.tp_world_size==2 and torch.cuda.get_device_capability(ctx.device)==(7,5)
    try:
        widths=spec.get('replay_positive_span_tokens',[spec['prefill_cap']]);demand(sum(widths)==4096,'unknown width fixture')
        model,_=load_model(args.checkpoint,ctx,dtype=getattr(torch,spec['activation_dtype']),expert_nvfp4=True)
        if spec.get('kv_cache_dtype_flag')=='fp8':
            from relicllm.models.qwen4_exp.tiered_qsa import TieredQSALaunch
            model._tiered_qsa_launch=TieredQSALaunch.from_env(fp8_kv=True)
        model.prepare_iteration_rope(1048576)
        # Match the archived server's cache geometry: its lane limit is --max-model-len, not the
        # prompt plus output. A smaller capacity changes the optional device shadow and the pooled
        # index page geometry, so it is not the configuration the archived IDs were produced in.
        capacity=int(os.environ.get('Q4_CACHE_CAPACITY','1048576')); demand(capacity>=4096+128,'capacity below this request')
        def new():return model.make_cache(1,capacity,tiered=True)
        # Trace only post-gather scores at the actual common-history fork, never post-divergence.
        from relicllm.models.qwen4_exp import runtime as rt
        gathered_orig=rt.gather_logits
        notes={}; capture_label=None
        def gathered(*args, **kwargs):
            scores=gathered_orig(*args,**kwargs)
            if capture_label is not None:
                v=scores.detach().view(-1); top,ids=v.float().topk(8)
                notes[capture_label]={'top_ids':ids.cpu().tolist(),'scores':top.cpu().tolist(),
                                    'base_minus_candidate':float((v[plan['expected_at_fork'][plan['arms'][0]]].float()-v[plan['expected_at_fork'][plan['arms'][1]]].float()).item())}
            return scores
        rt.gather_logits=gathered
        def step(cache,ids,emit=True):
            z=model.forward_iteration([torch.tensor([ids],dtype=torch.long,device='cpu')],[cache],[emit]);
            if not emit:
                assert z is None;torch.cuda.current_stream(ctx.device).synchronize();return None
            return int(next_token_from_logits(z,ctx,batch_size=1).item())
        def prefill(prompt):
            cc=new();idx=0
            for w in widths:
                t=step(cc,prompt[idx:idx+w],idx+w==len(prompt));idx+=w
            return cc,t
        root=args.out; root.mkdir(exist_ok=True); native=[]
        for index,prompt in enumerate(prompts[:s+1]):
            cc,t=prefill(prompt)
            if index!=s:
                ids=[t]
                for j in range(127):ids.append(step(cc,[ids[-1]]))
                # Timing warmup has no archived output. Do not compare later histories of different arms.
                if index>0:demand(ids==rows[index-1]['output_ids'],'earlier native benchmark did not reproduce; would not be an equivalent serving history')
                del cc;continue
            cuts={i['number_of_decode_inputs_already_consumed'] for i in plan['cuts']}
            for cut in range(len(h)+1):
                native.append(t);wanted=expected if cut==len(h) else h[cut]
                if args.mode=='probe':
                    # Stability probe: record whatever this process picked and keep going. It never
                    # writes state, so it cannot be used to attribute anything. The per-cut step
                    # below still has to run, or `t` never advances and every cut repeats the first.
                    if cut<len(h):
                        capture_label='native' if cut==len(h)-1 else None
                        t=step(cc,[h[cut]]); capture_label=None
                    continue
                if t!=wanted:
                    # A failed native control is a result, not a crash: keep what was observed.
                    with (root/f's{s}.{args.mode}.{arm}.rank{ctx.rank}.json').open('x') as f:
                        json.dump(dict(mode=args.mode,plan=plan,decoder=arm,native=native,expected_native=h+[expected],
                                       failed_at_cut=cut,observed_instead_of_expected=t,state_readback='not reached'),f,indent=2)
                demand(t==wanted,f'native control no longer reproduces up to first fork: cut={cut} observed={t} expected={wanted}')
                if args.mode=='capture' and cut in cuts:
                    saved_native=read_native(cc)
                    # Diagnostic-only; native states are retained exclusively for testing the projection controls.
                    with (root/f's{s}.{arm}.after{cut}.native.rank{ctx.rank}.pt').open('xb') as f:
                        torch.save(dict(state=saved_native, sha256=state_hash(saved_native)), f)
                    projected,stats=canonicalize(saved_native,native_fp16=plan['state_protocol']=='native_fp16_fp8');
                    if plan['state_protocol']=='native_fp16_fp8':demand(not any(x[0] for x in stats.values()),'loss in native-format bridge')
                    artifact={'state':projected,'id':dict(arm=arm,rank=ctx.rank,cut=cut,plan=plan),'sha256':state_hash(projected),'projection_changed_total':stats}
                    with statefile(root,arm,s,ctx.rank,cut).open('xb') as f:torch.save(artifact,f)
                if cut<len(h):
                    capture_label='native' if cut==len(h)-1 else None
                    t=step(cc,[h[cut]]); capture_label=None
            del cc
        rec={'mode':args.mode,'plan':plan,'native':native,'decoder':arm,
             'state_readback':'bitwise canonical' if args.mode=='capture' else 'none','rows':[]}
        if args.mode=='probe':
            rec['expected_at_fork']=expected; rec['reproduced_expected_at_fork']=native[-1]==expected
        if args.mode=='replay':
            for cut in sorted(cuts):
                for src in plan['arms']:
                    a=torch.load(statefile(root,src,s,ctx.rank,cut),map_location='cpu',weights_only=True)
                    demand(a['id']==dict(arm=src,rank=ctx.rank,cut=cut,plan=plan) and a['sha256']==state_hash(a['state']),'invalid or stale state artifact')
                    c=restore(new(),a['state']);demand(c.length==4096+cut,'wrong cut')
                    observed=[]; match=True
                    for i in range(cut,len(h)):
                        capture_label=f'cut{cut}.{src}' if i==len(h)-1 else None
                        got=step(c,[h[i]]); capture_label=None; observed.append(got)
                        if i+1<len(h) and got!=h[i+1]:match=False;break  # never compare predictions after an early fork
                    rec['rows'].append(dict(origin=src,cut=cut,common_history_reproduced=match,picks=observed,
                        pick_at_fork=observed[-1] if match else None,projection_sha256=a['sha256'],projection_changed_total=a['projection_changed_total']))
                    del c,a
        rec['observed_global_fork_scores']=notes
        json_new(root/f's{s}.{args.mode}.{arm}.rank{ctx.rank}.json',rec)
    finally:
        dist.destroy_process_group()


def summarize(root,plan):
    s=plan['sample']; a,b=plan['arms']; controls={}; matrix={}; origins={}
    for d in (a,b):
        reports=[json.loads((root/f's{s}.replay.{d}.rank{r}.json').read_bytes()) for r in (0,1)]
        for v in reports:
            demand(v['plan']==plan and v['decoder']==d and v['native']==plan['common']+[plan['expected_at_fork'][d]],'wrong plan or native picks')
        for i,v in enumerate(reports[0]['rows']):
            w=reports[1]['rows'][i];demand((v['origin'],v['cut'],v['picks'])==(w['origin'],w['cut'],w['picks']), 'TP choices disagree')
            state_sig=tuple(row['rows'][i]['projection_sha256'] for row in reports);okey=(v['cut'],v['origin']);demand(state_sig==origins.setdefault(okey,state_sig), 'different incoming state across decoders')
            key=(v['cut'],v['origin'],d); demand(key not in matrix,'duplicate row');matrix[key]=v['pick_at_fork'];controls[key]=v['common_history_reproduced']
    ret=[]
    for item in plan['cuts']:
        k=item['number_of_decode_inputs_already_consumed']; grid=[[matrix[k,o,d] for d in (a,b)] for o in (a,b)]; ok=all(controls[k,o,d] for o in (a,b) for d in (a,b)) and all(matrix[k,d,d]==plan['expected_at_fork'][d] for d in (a,b))
        ret.append({'cut':k,'rows_are_state_origin_columns_decoder':grid,'interpret':ok,
                    'changes_when_only_decoder_swapped':([grid[i][0]!=grid[i][1] for i in (0,1)] if ok else None),
                    'changes_when_only_state_swapped':([grid[0][i]!=grid[1][i] for i in (0,1)] if ok else None)})
    return {'plan':plan,'results':ret,'qualification':'Conditional on projected states, native reproduction and TP agreement. A negative contrast does not prove invariance on native state or on other prompts.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['plan','capture','replay','summarize','probe']);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--a',default='base');p.add_argument('--b',default='resident-both-ar');p.add_argument('--sample',type=int,choices=(1,2,3),default=2);p.add_argument('--arm');p.add_argument('--checkpoint');p.add_argument('--out',type=Path);args=p.parse_args();plan,prompts,_=prepare(args)
    if args.mode=='plan':print(json.dumps(plan,indent=2))
    elif args.mode=='summarize':print(json.dumps(summarize(args.out,plan),indent=2))
    else:execute(args,plan,prompts)

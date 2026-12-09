"""Command-line entry points for the unified PocketLLM API."""

from __future__ import annotations

import argparse
import json
import os
import sys

from relicllm.api import (
    ConfigurationError,
    EngineArgs,
    UnsupportedFeatureError,
    backend_hint,
    device_hint,
)
from relicllm.backends.cli_surface import add_declared_options, resolved_options
from relicllm.runtime.kv_spec import VALID_KV_CACHE_DTYPES

# The bench subcommand's parser and orchestrator. Module level rather than deferred, because
# `build_parser()` registers the subcommand for every invocation -- a deferred import would not defer
# anything. This does pull the measurement client (and numpy, for the statistics) into the CLI's import
# graph, which `serve` alone would not need; that is the cost of the second subcommand, and it is paid
# once at parse time, not per request.
import relicllm.cli.bench as bench
from relicllm.backends.factory import create_backend, select_backend
from relicllm.server.openai import serve
from relicllm.supervisor import TensorParallelSupervisor

# The one spelling of the platform set. It used to be a literal here and another in
# `relicllm/api/types.py`: two copies that had to agree, one rendering `--help` and the other
# validating the value `--help` had just offered. The device plane that resolves `auto` is the
# concept's owner, so the name comes from there.
from relicllm.runtime.device import PLATFORMS as DEVICE_PLATFORMS

#: The runtimes ``--backend`` accepts, in the order ``--help`` lists them. ``auto`` is the routing
#: rule over the rest. Kept as a literal rather than read off ``capabilities.RUNTIMES`` so that the
#: parser is self-contained and does not import the backend table just to print its choices -- and
#: ``tests/test_runtime_capabilities.py`` pins the two to agree, which is what keeps this list from
#: drifting from the declaration it names.
_SERVED_BACKENDS: tuple[str, ...] = ("auto", "torch", "v41", "mimo", "xing4", "qwen4_exp")


def _device_platform(value: str) -> str:
    """``--device``'s type: the platform, or a refusal naming the flag that answers a card.

    ``choices`` alone would print ``invalid choice: 'cuda:2'``, which is true and unhelpful -- the
    whole of U3's migration is that the value is well formed and belongs to a different flag, and a
    message that does not say so is a message an operator answers by reading the source.
    """
    if value not in DEVICE_PLATFORMS:
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(DEVICE_PLATFORMS)}, got {value!r}{device_hint(value)}"
        )
    return value


def _backend_name(value: str) -> str:
    """``--backend``'s type: a live runtime, or a refusal that names the retired one.

    The same shape as :func:`_device_platform`, and for the same reason: ``choices`` alone would
    answer ``--backend cpp`` with ``invalid choice: 'cpp'``, when the value is a runtime this
    distribution no longer ships and the caller needs to be told that rather than left to guess at
    the spelling.
    """
    if value not in _SERVED_BACKENDS:
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(_SERVED_BACKENDS)}, got {value!r}{backend_hint(value)}"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="relicllm", description="RelicLLM unified inference interface")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve_parser = subparsers.add_parser("serve", help="start the OpenAI-compatible server")
    serve_parser.add_argument("--model", required=True, help="checkpoint directory or model path")
    serve_parser.add_argument(
        "--backend",
        type=_backend_name,
        default="auto",
        metavar="NAME",
        help=(
            f"runtime to serve with: {', '.join(_SERVED_BACKENDS)} (default: auto, which routes by "
            "the checkpoint's own declarations)"
        ),
    )
    serve_parser.add_argument("--tokenizer-path")
    serve_parser.add_argument(
        "--config-path",
        help=(
            "the runtime profile: a runtime's own hyperparameters and quantisation selection, "
            "expanded by that runtime's loader. Not the checkpoint's config.json -- that one is "
            "--checkpoint-config-path"
        ),
    )
    serve_parser.add_argument(
        "--checkpoint-config-path",
        help=(
            "the checkpoint's own config.json (or the config to read a GGUF's architecture from), "
            "used to decide which runtime serves this model. Defaults to <model>/config.json. "
            "Not a runtime profile -- that one is --config-path"
        ),
    )
    serve_parser.add_argument("--model-format", choices=["auto", "safetensors", "gguf"], default="auto")
    serve_parser.add_argument("--tensor-parallel-size", type=int, default=1)
    serve_parser.add_argument("--tensor-parallel-rank", type=int, default=0)
    serve_parser.add_argument(
        "--tensor-parallel-supervisor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="supervise local TP ranks automatically (default: enabled)",
    )
    serve_parser.add_argument(
        "--tensor-parallel-startup-timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="rank startup timeout in seconds (default: 300)",
    )
    serve_parser.add_argument(
        "--tensor-parallel-shutdown-timeout",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="rank shutdown timeout in seconds (default: 30)",
    )
    serve_parser.add_argument("--tensor-parallel-master-addr")
    serve_parser.add_argument("--tensor-parallel-master-port", type=int)
    serve_parser.add_argument("--tensor-parallel-rendezvous-dir")
    serve_parser.add_argument(
        "--device",
        default="auto",
        type=_device_platform,
        choices=DEVICE_PLATFORMS,
        help=(
            "platform this process runs on: auto, cuda, ascend or cpu; `auto` asks the build "
            "(default: auto). A card is not a platform -- `--device cuda:2` is refused by name, "
            "because `--device-ids` answers it"
        ),
    )
    serve_parser.add_argument(
        "--device-ids",
        default=None,
        metavar="L",
        help=(
            "cards the ranks run on, comma-separated and in rank order, so rank r takes the r-th; "
            "default is each rank's own card, which is what a per-rank CUDA_VISIBLE_DEVICES did"
        ),
    )
    serve_parser.add_argument("--max-model-len", type=int)
    serve_parser.add_argument("--dtype")
    serve_parser.add_argument(
        "--kv-cache-dtype",
        default="auto",
        help=(
            "storage dtype for attention caches, validated by the selected backend: "
            f"{', '.join(VALID_KV_CACHE_DTYPES)}. Formal Qwen4 SM75 token iteration "
            "supports experimental fp8/fp8_e4m3 with unit K/V scales; 'auto' honors "
            "POCKETLLM_QWEN4_KV_FP8 for that runtime and otherwise keeps its default"
        ),
    )
    serve_parser.add_argument("--prefill-chunk-tokens", type=int, default=0)
    serve_parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
    serve_parser.add_argument(
        "--max-batch-size",
        type=int,
        default=1,
        help=(
            "rows the batch scheduler may run at once. Above 1 this asks for the batch path on a "
            "backend that has one; a backend without a scheduler refuses it rather than accepting "
            "a width it cannot honour"
        ),
    )
    serve_parser.add_argument(
        "--enable-batching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "serve through the batch scheduler (default: on for backends that own one). "
            "--no-enable-batching forces the serialized session, and cannot be combined with a "
            "--max-batch-size above 1"
        ),
    )
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    # Kept for launches that still pass it, and accepted on every runtime; see
    # `capabilities.IGNORED_OPTIONS`. It was the retired engine's choice of two
    # execution programs, and no runtime here reads it.
    serve_parser.add_argument("--engine-kind", default="auto",
                              choices=["auto", "qwen", "persistent"])
    # Matches the legacy server default: routed experts live in host memory so
    # a 4x2080Ti box can hold the model. "gpu" needs far more device memory.
    serve_parser.add_argument("--routed-experts-device", choices=["gpu", "cpu"], default="cpu")
    serve_parser.add_argument("--pd-mode", choices=["off", "scheduler"], default="scheduler")
    serve_parser.add_argument("--attention-window", type=int, default=0)
    serve_parser.add_argument("--attention-sink-tokens", type=int, default=0)
    serve_parser.add_argument("--speculative-method", choices=["mtp", "dspark", "dflash2"])
    serve_parser.add_argument("--speculative-tokens", type=int, default=1)
    serve_parser.add_argument("--served-model-name", help="model id reported by /v1/models")
    serve_parser.add_argument(
        "--backend-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "backend-specific option, by the key a runtime declares it under; repeatable, parsed as "
            "JSON when possible, and beats the flag that spells the same option"
        ),
    )
    serve_parser.add_argument(
        "--supervised-child",
        action="store_true",
        help=argparse.SUPPRESS,  # internal flag for supervisor-launched children
    )
    # The runtimes' own levers, one flag each, read out of the declarations they carry. Added last
    # so the host's flags above keep their order in `--help` and the generated sections follow them.
    add_declared_options(serve_parser)
    # `bench` is the second subcommand: measurement is a verb beside serving, the way `vllm bench
    # serve` sits beside `vllm serve`. It carries no serve flags of its own -- the command that starts
    # the server goes after `--` -- so registering it here does not touch the surface above.
    bench.add_subparser(subparsers)
    return parser


def _backend_options(namespace: argparse.Namespace) -> dict[str, object]:
    options: dict[str, object] = {
        "engine_kind": namespace.engine_kind,
        "routed_experts_device": namespace.routed_experts_device,
        "pd_mode": namespace.pd_mode,
    }
    nccl_id_path = os.getenv("POCKETLLM_NCCL_ID_PATH") or os.getenv("NCCL_ID_PATH")
    if nccl_id_path:
        options["nccl_id_path"] = nccl_id_path
    for item in namespace.backend_option or []:
        key, separator, raw = str(item).partition("=")
        if not separator or not key.strip():
            raise SystemExit(f"--backend-option expects KEY=VALUE, got {item!r}")
        try:
            # JSON keeps numbers, booleans, and nested values typed; a bare
            # string stays a string so paths do not need quoting.
            value = json.loads(raw)
        except ValueError:
            value = raw
        options[key.strip()] = value
    return options


def _args(namespace: argparse.Namespace) -> EngineArgs:
    return EngineArgs(
        model=namespace.model,
        backend=namespace.backend,
        tokenizer_path=namespace.tokenizer_path,
        config_path=namespace.config_path,
        checkpoint_config_path=namespace.checkpoint_config_path,
        model_format=namespace.model_format,
        tensor_parallel_size=namespace.tensor_parallel_size,
        tensor_parallel_rank=namespace.tensor_parallel_rank,
        device=namespace.device,
        device_ids=namespace.device_ids,
        max_model_len=namespace.max_model_len,
        dtype=namespace.dtype,
        kv_cache_dtype=namespace.kv_cache_dtype,
        prefill_chunk_tokens=namespace.prefill_chunk_tokens,
        enable_prefix_caching=namespace.enable_prefix_caching,
        max_batch_size=namespace.max_batch_size,
        enable_batching=namespace.enable_batching,
        attention_window=namespace.attention_window,
        attention_sink_tokens=namespace.attention_sink_tokens,
        speculative_method=namespace.speculative_method,
        speculative_tokens=namespace.speculative_tokens,
        backend_options=_backend_options(namespace),
        # The flags generated from the runtimes' declarations, plus the host flags that spell one
        # (`--prefill-chunk-tokens`). They are a separate field from `backend_options` because they
        # are a different tier: `--backend-option` names an option outright and wins, which is the
        # order `decode_options` states once for every runtime.
        resolved_options=resolved_options(namespace),
    )


def _emit_readiness(rank: int) -> None:
    """Emit the exact marker the supervisor waits for."""
    print(f"POCKETLLM_RANK_READY rank={rank}", flush=True)


def _supervised_command(original_argv: list[str]) -> list[str]:
    """Build child argv from parent argv, preserving all serve arguments."""
    result: list[str] = []
    excluded = {
        "--tensor-parallel-supervisor",
        "--no-tensor-parallel-supervisor",
        "--tensor-parallel-rank",
        "--supervised-child",
    }
    skip_next = False
    for index, item in enumerate(original_argv):
        if skip_next:
            skip_next = False
            continue
        if item in excluded:
            if index + 1 < len(original_argv) and not original_argv[index + 1].startswith("-"):
                skip_next = True
            continue
        if any(item.startswith(prefix + "=") for prefix in excluded):
            continue
        result.append(item)
    result.extend(("--no-tensor-parallel-supervisor", "--supervised-child"))
    return result


def main(argv: list[str] | None = None) -> int:
    # The `--` in a bench invocation separates bench's flags from the serve command to launch, and
    # argparse has no way to keep that tail intact through `parse_args`. Split it here, before the
    # parse, so the serve command reaches the launcher verbatim and never meets a parser that would
    # reinterpret it.
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["bench"]:
        head, tail = bench._split_serve_tail(raw[1:])
        bench_args = bench.build_parser().parse_args(head)
        return bench.run(bench_args, serve_argv=tail)

    args = build_parser().parse_args(raw)
    if args.command != "serve":
        return 2

    engine_args = _args(args)
    world = engine_args.tensor_parallel_size
    rank = engine_args.tensor_parallel_rank
    supervised = (
        world > 1
        and rank == 0
        and getattr(args, "tensor_parallel_supervisor", True)
        and not getattr(args, "supervised_child", False)
    )

    # Supervised parent: spawn ranks and monitor.
    if world > 1 and rank == 0 and supervised:
        # `--device` used to be refused here, and the refusal outlived its reason when U3 split the
        # name in two. A *platform* has nothing to conflict with automatic supervision, and
        # `--device-ids 2,3` is well defined under it -- rank r takes the r-th -- so both are
        # forwarded to every child and the parent only has to say which runtime it is starting.
        # Every adapter is dispatched by the same rule from here down, because every adapter takes
        # its rank from the rendezvous the supervisor publishes. The V4.1 adapter in particular
        # joins the group and loads inside the child, which is what the readiness marker below the
        # spawn is waiting for.
        #
        # This resolves the backend and refuses an unroutable checkpoint here, in the parent, before
        # any rank is started; a run whose ranks would each fail the same way is worse than one that
        # fails once.
        selected = select_backend(engine_args)
        iteration = selected == "qwen4_exp" and (engine_args.max_batch_size > 1 or engine_args.enable_batching)
        supervisor = TensorParallelSupervisor(
            command=[sys.executable, "-m", "relicllm", *_supervised_command(argv or sys.argv[1:])],
            world_size=world,
            startup_timeout=args.tensor_parallel_startup_timeout,
            shutdown_timeout=args.tensor_parallel_shutdown_timeout,
            master_addr=args.tensor_parallel_master_addr,
            master_port=args.tensor_parallel_master_port,
            rendezvous_dir=args.tensor_parallel_rendezvous_dir,
            rank_zero_graceful_shutdown=bool(iteration),
        )
        try:
            return supervisor.run()
        except KeyboardInterrupt:
            supervisor.cleanup()
            return 0

    # Rank child or manual launch: construct one backend and dispatch by role.
    backend = create_backend(engine_args)
    try:
        if rank == 0:
            # A supervised rank 0 must join collectives and finish model loading
            # before any worker can become ready. Single-rank and manual launches
            # retain their existing lazy-loading behavior.
            if getattr(args, "supervised_child", False):
                backend.prepare()
            model_name = args.served_model_name or args.model
            on_ready = (lambda: _emit_readiness(rank)) if getattr(args, "supervised_child", False) else None
            serve(backend, host=args.host, port=args.port, model=model_name, on_ready=on_ready)
        else:
            # Nonzero rank enters backend worker loop.
            on_ready = (lambda: _emit_readiness(rank)) if getattr(args, "supervised_child", False) else None
            try:
                backend.run_worker(on_ready=on_ready)
            except UnsupportedFeatureError as exc:
                if supervised:
                    raise ConfigurationError(
                        f"{engine_args.backend} backend does not support automatic TP supervision; "
                        f"use an external launcher or the legacy native executable: {exc}"
                    ) from exc
                raise
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

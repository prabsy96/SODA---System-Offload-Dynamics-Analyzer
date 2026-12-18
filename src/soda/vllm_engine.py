"""Offline vLLM integration. Import the optional engine only when requested."""

import gzip
import json
import tempfile
from pathlib import Path


def setup_engine(tracer):
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("Install vLLM with a compatible CUDA/PyTorch build to use --engine vllm") from exc

    args = tracer.args
    tracer.worker_dir = Path(tempfile.mkdtemp(prefix="workers-", dir=tracer.output_dir)).resolve()
    options = {
        "enforce_eager": getattr(args, "execution_mode", "eager") == "eager",
        "tensor_parallel_size": tracer.num_gpus,
        "dtype": "float16" if tracer.is_fp8 else args.precision,
        "seed": args.seed,
    }
    if tracer.is_fp8:
        options["quantization"] = "fp8"
    for key in ("enable_prefix_caching", "enable_chunked_prefill", "max_num_batched_tokens"):
        value = getattr(args, key, None)
        if value is not None:
            options[key] = value

    tracer.llm = LLM(
        model=tracer.model_name,
        trust_remote_code=tracer.trust_remote_code,
        profiler_config={"profiler": "torch", "torch_profiler_dir": str(tracer.worker_dir)},
        **options,
    )
    tracer.sampling_params = SamplingParams(
        temperature=0.0, max_tokens=tracer.max_new_tokens, ignore_eos=True,
    )
    tokenizer = tracer.llm.get_tokenizer()
    special = set(tokenizer.all_special_ids)
    vocab = [i for i in range(tokenizer.vocab_size) if i not in special]
    if not vocab:
        raise RuntimeError("Tokenizer has no ordinary token IDs")
    # Repeated requests deliberately share a prefix for warm-cache experiments.
    ids = [vocab[i % len(vocab)] for i in range(tracer.seq_len)]
    tracer.model_inputs = [{"prompt_token_ids": ids.copy()} for _ in range(tracer.batch_size)]
    tracer.engine_metrics = {"requested_options": options, "worker_dir": tracer.worker_dir.name}


def generate(tracer):
    outputs = tracer.llm.generate(tracer.model_inputs, tracer.sampling_params, use_tqdm=False)
    if len(outputs) != tracer.batch_size or any(
        len(request.prompt_token_ids) != tracer.seq_len
        or len(request.outputs[0].token_ids) != tracer.max_new_tokens
        for request in outputs
    ):
        raise RuntimeError("vLLM returned a different workload than requested")


def export_trace(tracer):
    """Combine worker events without sharing process-local Kineto identifiers."""
    events = []
    workers = []
    base = None
    graph_launches = 0
    for path in sorted(tracer.worker_dir.rglob("*")):
        if not path.name.endswith((".json.gz", ".json")):
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            trace = json.load(handle)
        entries = trace.get("traceEvents", []) if isinstance(trace, dict) else []
        kernels = [e for e in entries if e.get("cat") == "kernel" and e.get("ph") == "X"]
        if not kernels:
            continue
        origin = trace.get("baseTimeNanoseconds", 0)
        if base is None:
            base = origin
        if bool(base) != bool(origin):
            raise RuntimeError("Incompatible worker trace clock origins")
        offset = (origin - base) / 1000
        worker = len(workers)
        workers.append({"file": str(path.relative_to(tracer.worker_dir)), "kernels": len(kernels)})
        for event in entries:
            if "ts" in event:
                event["ts"] += offset
            args = event.get("args")
            if isinstance(args, dict):
                for key in ("correlation", "External id"):
                    if args.get(key) is not None:
                        args[key] = f"{worker}:{args[key]}"
            if event.get("cat") in ("cuda_runtime", "cuda_driver") and "GraphLaunch" in event.get("name", ""):
                graph_launches += 1
            event["soda_worker"] = worker
        events.extend(entries)

    if len(workers) != tracer.num_gpus:
        raise RuntimeError(
            f"Expected {tracer.num_gpus} GPU worker traces, found {len(workers)} in {tracer.worker_dir}"
        )
    tracer.engine_metrics.update(workers=workers, graph_launches=graph_launches)
    combined = {"traceEvents": events, "baseTimeNanoseconds": base}
    with tracer.trace_file.open("w", encoding="utf-8") as handle:
        json.dump(combined, handle)

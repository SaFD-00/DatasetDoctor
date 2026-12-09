"""Model adapters. Loading happens before an episode; inference is timed by Runner.

No adapter has access to reference annotations, generation logs or arbitrary tools.
The production adapter accepts PIL pixels supplied by the episode service, never
image filenames/URLs supplied by the language model. Heavy packages are optional.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import copy
import importlib.metadata
from pathlib import Path
import sys
import time
from typing import Any, Protocol


class ModelError(RuntimeError):
    """A model could not complete inference in the declared execution profile."""


@dataclass(frozen=True)
class ModelResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    elapsed_s: float = 0.0
    peak_vram_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    device_used_bytes: int | None = None
    thinking_stripped: bool = False
    # Set by QwenVLMBackend (None from test doubles). ``output_tokens`` counts
    # every generated token: thinking + the </think> token + answer.
    thinking_tokens: int | None = None
    thinking_forced_close: bool | None = None
    answer_tokens: int | None = None
    # For offline analysis only; never part of ``text`` or conversation history.
    thinking_text: str | None = None

    def usage(self) -> dict[str, Any]:
        def mb(value: int | None) -> float | None:
            return None if value is None else value / (1024 * 1024)

        return {
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "elapsed_s": self.elapsed_s,
            "peak_vram_mb": mb(self.peak_vram_bytes),
            "peak_reserved_mb": mb(self.peak_reserved_bytes),
            "device_used_mb": mb(self.device_used_bytes),
        }


class ModelBackend(Protocol):
    """Messages use HF multimodal content; images are decoded PIL.Image values.

    Optional members used by agents: ``box_format`` (model-facing box convention),
    ``count_tokens(messages)``, ``max_input_tokens``, ``max_new_tokens`` and
    ``reserved_output_tokens`` (most tokens one call can generate, thinking included).
    """

    def generate(self, messages: list[dict[str, Any]]) -> ModelResponse: ...


# Box convention a checkpoint family emits, keyed by ``config.architectures[0]``.
# Qwen3.5 uses the Qwen3-VL grounding convention: [x1,y1,x2,y2] on a 0-1000 grid of the image shown.
BOX_FORMATS = {
    "Qwen3_5ForConditionalGeneration": "norm1000_xyxy",
}
DTYPES = ("bfloat16", "float16")
ATTN_IMPLEMENTATIONS = ("sdpa", "eager", "flash_attention_2")
# Thinking effort "medium". Qwen3.5's chat template only switches thinking on or
# off and greedy thinking may not close </think>, so thinking is on with a per-call
# budget: </think> is forced after THINKING_BUDGET thinking tokens (budget forcing).
CHAT_TEMPLATE_KWARGS = {"enable_thinking": True}
THINKING_BUDGET = 1024
THINK_END = "</think>"
_PIXEL_PROBE_SIZE = (640, 480)


def box_format_for(architecture: str) -> str:
    if architecture not in BOX_FORMATS:
        raise ModelError(
            f"No measured box coordinate convention for architecture {architecture!r}; "
            f"known: {sorted(BOX_FORMATS)}. Run a grounding calibration probe and add it to BOX_FORMATS."
        )
    return BOX_FORMATS[architecture]


def stop_token_ids(declared: int | list[int] | None, tokenizer_eos: int | None) -> list[int]:
    """Token IDs that end generation: the checkpoint's EOS plus the tokenizer's.

    Chat templates end an assistant turn with the tokenizer's EOS (Qwen:
    <|im_end|>), which a checkpoint config may omit (Qwen3.5 declares only
    <|endoftext|>). Without it the model goes on to write the next turns itself.
    """
    ids = set(declared if isinstance(declared, list) else [] if declared is None else [declared])
    if tokenizer_eos is not None:
        ids.add(tokenizer_eos)
    if not ids:
        raise ModelError("Neither the checkpoint nor the tokenizer declares an end-of-sequence token")
    return sorted(ids)


def reserved_output_tokens(max_new_tokens: int) -> int:
    """Most tokens one generate call can emit: thinking budget, </think>, answer."""
    return THINKING_BUDGET + 1 + max_new_tokens


def split_thinking_tokens(token_ids: list[int], think_end_id: int,
                          budget: int) -> tuple[list[int], list[int], bool, bool]:
    """Split one generation into (thinking, answer, closed, forced) token IDs.

    The prompt opens the think block, so generated tokens are thinking up to the
    first ``think_end_id``. ``ThinkingBudgetProcessor`` puts it at index ``budget``
    when the model has not closed earlier, so a close there is the forced one.
    """
    if think_end_id not in token_ids:
        return list(token_ids), [], False, False
    end = token_ids.index(think_end_id)
    return list(token_ids[:end]), list(token_ids[end + 1:]), True, end == budget


class ThinkingBudgetProcessor:
    """Logits processor: once ``budget`` tokens were generated without
    ``think_end_id``, that token is the only allowed next token.

    Tokens before ``prompt_length`` are the prompt, whose history may hold
    closed think blocks; only generated tokens are inspected.
    """

    def __init__(self, think_end_id: int, budget: int, prompt_length: int) -> None:
        self.think_end_id, self.budget, self.prompt_length = think_end_id, budget, prompt_length

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        generated = input_ids[:, self.prompt_length:]
        if generated.shape[-1] < self.budget:
            return scores
        closed = (generated == self.think_end_id).any(dim=-1, keepdim=True)
        forced = scores.new_full(scores.shape, float("-inf"))
        forced[:, self.think_end_id] = 0.0
        return scores.where(closed, forced)


class AnswerBudgetCriteria:
    """Stopping criterion: stop once ``budget`` tokens followed the first
    generated ``think_end_id`` (the answer budget of one call)."""

    def __init__(self, think_end_id: int, budget: int, prompt_length: int) -> None:
        self.think_end_id, self.budget, self.prompt_length = think_end_id, budget, prompt_length

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        generated = input_ids[:, self.prompt_length:]
        is_end = generated == self.think_end_id
        answer_tokens = generated.shape[-1] - 1 - is_end.int().argmax(dim=-1)
        return is_end.any(dim=-1) & (answer_tokens >= self.budget)


def kernel_implementations(module: Any) -> dict[str, str]:
    """Report which implementation each hub-kernel-with-fallback function uses.

    transformers wraps optional fused kernels (flash-linear-attention,
    causal-conv1d) so that a missing package silently selects a slow PyTorch
    reference path. The wrapper keeps both callables in its closure.
    """
    found: dict[str, str] = {}
    for name, value in vars(module).items():
        closure = getattr(value, "__closure__", None)
        if not closure:
            continue
        cells = {}
        for var, cell in zip(value.__code__.co_freevars, closure):
            try:
                cells[var] = cell.cell_contents
            except ValueError:
                continue
        implementation, reference = cells.get("implementation"), cells.get("torch_function")
        if callable(implementation) and callable(reference):
            found[cells.get("func_name", name)] = (
                "torch_reference" if implementation is reference
                else f"{implementation.__module__}.{implementation.__qualname__}"
            )
    return dict(sorted(found.items()))


class ScriptedBackend:
    """Deterministic CPU test double, explicitly excluded from scientific results.

    This is useful for testing parse failures and the tool protocol. It is not an
    oracle: callers provide responses, and this class never reads dataset files.
    """

    box_format = "norm1000_xyxy"

    def __init__(self, responses: list[str | dict[str, Any]]) -> None:
        import json

        self._responses = [json.dumps(x) if isinstance(x, dict) else x for x in responses]
        self.reset_episode()

    def reset_episode(self) -> None:
        self.index = 0
        self.calls: list[list[dict[str, Any]]] = []

    def generate(self, messages: list[dict[str, Any]]) -> ModelResponse:
        self.calls.append(copy.deepcopy(messages))
        if self.index >= len(self._responses):
            raise ModelError("ScriptedBackend has no response left; test script is incomplete")
        response = self._responses[self.index]
        self.index += 1
        return ModelResponse(text=response)

    def metadata(self) -> dict[str, Any]:
        return {"backend": "scripted_test_double", "official_eligible": False,
                "box_format": self.box_format}


def _validate_backend_args(*, model_id: Any, device: Any, dtype: Any, min_pixels: Any, max_pixels: Any,
                           max_new_tokens: Any, max_input_tokens: Any, attn_implementation: Any) -> None:
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"model_id must be a non-empty string, got {model_id!r}")
    for key, value in {"min_pixels": min_pixels, "max_pixels": max_pixels,
                       "max_new_tokens": max_new_tokens,
                       "max_input_tokens": max_input_tokens}.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer, got {value!r}")
    if min_pixels > max_pixels:
        raise ValueError(f"min_pixels={min_pixels} cannot exceed max_pixels={max_pixels}")
    reserved = reserved_output_tokens(max_new_tokens)
    if reserved >= max_input_tokens:
        raise ValueError(f"max_new_tokens={max_new_tokens} plus the {THINKING_BUDGET}-token thinking budget reserves "
                         f"{reserved} output tokens, which must be below max_input_tokens={max_input_tokens}")
    if not isinstance(device, str) or not device.startswith("cuda"):
        raise ValueError(f"This unquantized profile requires one CUDA GPU, got device={device!r}")
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    if attn_implementation not in ATTN_IMPLEMENTATIONS:
        raise ValueError(f"attn_implementation must be one of {ATTN_IMPLEMENTATIONS}, got {attn_implementation!r}")


class QwenVLMBackend:
    """Unquantized BF16/FP16 Hugging Face image-text-to-text model on one CUDA GPU.

    Any checkpoint loadable by ``AutoModelForImageTextToText`` is accepted once
    its architecture has a measured box convention in ``BOX_FORMATS``. The
    adapter fails on CPU, OOM, quantized weights or an excessive context rather
    than silently switching precision, model or profile.

    The constructor defaults to local_files_only=True, so timed episodes never
    trigger model downloads. ``prefetch_model`` is the explicit preparation path.

    Thinking is on (``CHAT_TEMPLATE_KWARGS``). Each call is one greedy
    ``generate`` in which ``ThinkingBudgetProcessor`` forces </think> once
    ``THINKING_BUDGET`` thinking tokens were generated without it, and
    ``AnswerBudgetCriteria`` limits the answer after </think> to
    ``max_new_tokens``. Only the answer is returned as ``ModelResponse.text``;
    the thinking is reported per call in ``metadata()["thinking_calls"]``.
    ``reserved_output_tokens`` (= THINKING_BUDGET + 1 + max_new_tokens) is the
    most one call can generate.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        *,
        revision: str | None = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        min_pixels: int = 65536,
        max_pixels: int = 1003520,
        max_new_tokens: int = 1024,
        max_input_tokens: int = 32768,
        local_files_only: bool = True,
        attn_implementation: str = "sdpa",
    ) -> None:
        _validate_backend_args(model_id=model_id, device=device, dtype=dtype, min_pixels=min_pixels,
                               max_pixels=max_pixels, max_new_tokens=max_new_tokens,
                               max_input_tokens=max_input_tokens, attn_implementation=attn_implementation)
        try:
            import huggingface_hub
            import torch
            import transformers
        except ImportError as exc:
            raise ModelError("Install annotrepair-bench[vlm] before constructing QwenVLMBackend") from exc
        if not torch.cuda.is_available():
            raise ModelError("CUDA GPU is unavailable; no unreported CPU/precision fallback is used")
        self.torch = torch
        self.device = torch.device(device)
        self.model_id = model_id
        self.revision = revision
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.attn_implementation = attn_implementation
        self.reserved_output_tokens = reserved_output_tokens(max_new_tokens)
        self._deadline: float | None = None
        load_start = time.perf_counter()
        common: dict[str, Any] = {"local_files_only": local_files_only, "trust_remote_code": False}
        if revision is not None:
            common["revision"] = revision
        config = transformers.AutoConfig.from_pretrained(model_id, **common)
        architectures = getattr(config, "architectures", None) or []
        if len(architectures) != 1:
            raise ModelError(f"{model_id} declares architectures {architectures!r}; exactly one is required")
        self.architecture = architectures[0]
        self.model_type = config.model_type
        self.box_format = box_format_for(self.architecture)
        # ``size`` holds pixel AREAS (shortest_edge=min, longest_edge=max).
        self.processor = transformers.AutoProcessor.from_pretrained(
            model_id, size={"shortest_edge": min_pixels, "longest_edge": max_pixels}, **common
        )
        self.pixel_probe = self._check_pixel_budget()
        # Explicit dtype. No BitsAndBytes/GPTQ/AWQ or device_map=auto.
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_id, config=config, dtype=getattr(torch, dtype), device_map={"": str(self.device)},
            attn_implementation=attn_implementation, **common,
        ).eval()
        if getattr(self.model, "is_quantized", False):
            raise ModelError("Quantized models are outside the declared benchmark profile")
        if type(self.model).__name__ != self.architecture:
            raise ModelError(f"Loaded {type(self.model).__name__}, expected {self.architecture}")
        self.load_time_s = time.perf_counter() - load_start
        # The snapshot directory name is the commit the weights were loaded from.
        self.resolved_revision = Path(huggingface_hub.snapshot_download(
            model_id, revision=revision, local_files_only=True)).name
        tokenizer = self.processor.tokenizer
        self.think_end_id = self._think_end_token()
        eos_ids = stop_token_ids(self.model.generation_config.eos_token_id, tokenizer.eos_token_id)
        self.generation_config = transformers.GenerationConfig(
            max_new_tokens=self.reserved_output_tokens, do_sample=False, num_beams=1,
            repetition_penalty=1.0, use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0],
        )
        text_config = getattr(self.model.config, "text_config", self.model.config)
        self.layer_types = dict(Counter(getattr(text_config, "layer_types", None) or []))
        self.kernels = kernel_implementations(sys.modules[type(self.model).__module__])
        packages = ("torch", "transformers", "accelerate", "flash-linear-attention", "causal-conv1d", "flash-attn")
        self._package_versions = {}
        for name in packages:
            try:
                self._package_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                self._package_versions[name] = None
        self.reset_episode()

    def _check_pixel_budget(self) -> dict[str, Any]:
        """Prove the processor honors the declared pixel budget on a probe image."""
        from PIL import Image

        image_processor = self.processor.image_processor
        size = image_processor.size
        resolved = {"shortest_edge": getattr(size, "shortest_edge", None),
                    "longest_edge": getattr(size, "longest_edge", None)}
        if resolved != {"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels}:
            raise ModelError(f"Image processor ignored the pixel budget: resolved size {resolved}")
        probe = self.processor.image_processor(images=[Image.new("RGB", _PIXEL_PROBE_SIZE)], return_tensors="pt")
        grid = [int(x) for x in probe["image_grid_thw"][0]]
        patch = int(image_processor.patch_size)
        area = grid[1] * grid[2] * patch * patch
        if not self.min_pixels <= area <= self.max_pixels:
            raise ModelError(f"Probe {_PIXEL_PROBE_SIZE} resized to {area} px, outside "
                             f"[{self.min_pixels}, {self.max_pixels}] (grid {grid}, patch {patch})")
        return {"image_size": list(_PIXEL_PROBE_SIZE), "grid_thw": grid, "patch_size": patch, "pixels": area}

    def _think_end_token(self) -> int:
        """Token ID of </think>, after proving that budget forcing can count on it:
        </think> is one token and the generation prompt opens the think block."""
        ids = self.processor.tokenizer.encode(THINK_END, add_special_tokens=False)
        if len(ids) != 1:
            raise ModelError(f"{THINK_END} tokenizes to {ids}; budget forcing needs a single token")
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "probe"}]}],
            tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS,
        )
        if not prompt.endswith("<think>\n"):
            raise ModelError(f"Thinking generation prompt ends with {prompt[-40:]!r}, not an opened <think> block")
        return ids[0]

    def reset_episode(self) -> None:
        """No conversation/KV state survives an episode. Weights remain loaded."""
        self._deadline = None
        # Qwen VL implementations keep a per-generation RoPE offset cache on the
        # inner model. Prefill recomputes it; clear it at the episode boundary too.
        inner_model = getattr(self.model, "model", None)
        if inner_model is not None and hasattr(inner_model, "rope_deltas"):
            inner_model.rope_deltas = None
        self.torch.cuda.reset_peak_memory_stats(self.device)
        self._memory = {"peak_allocated_mb": None, "peak_reserved_mb": None, "peak_device_used_mb": None}
        self._thinking_calls: list[dict[str, Any]] = []

    def set_deadline(self, monotonic_deadline: float | None) -> None:
        self._deadline = monotonic_deadline

    def metadata(self) -> dict[str, Any]:
        explicit = {key: getattr(self.generation_config, key) for key in
                    ("do_sample", "num_beams", "repetition_penalty", "max_new_tokens", "use_cache",
                     "eos_token_id", "pad_token_id")}
        return {
            "backend": "transformers", "model_id": self.model_id,
            "requested_revision": self.revision,
            "resolved_revision": self.resolved_revision,
            "architecture": self.architecture, "model_type": self.model_type,
            "box_format": self.box_format,
            "dtype": str(self.model.dtype).removeprefix("torch."), "quantization": None,
            "device": str(self.device),
            "gpu": self.torch.cuda.get_device_name(self.device),
            "min_pixels": self.min_pixels, "max_pixels": self.max_pixels,
            "image_processor": type(self.processor.image_processor).__name__,
            "pixel_probe": copy.deepcopy(self.pixel_probe),
            "max_new_tokens": self.max_new_tokens,
            "max_input_tokens": self.max_input_tokens,
            "attn_implementation": self.attn_implementation,
            "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
            "thinking_budget": THINKING_BUDGET,
            "reserved_output_tokens": self.reserved_output_tokens,
            "generation": {"explicit": explicit,
                           "checkpoint_defaults": self.model.generation_config.to_diff_dict()},
            "layer_types": dict(self.layer_types),
            "kernels": dict(self.kernels),
            "thinking_forced_closes": sum(call["thinking_forced_close"] for call in self._thinking_calls),
            "thinking_calls": copy.deepcopy(self._thinking_calls),
            "memory": dict(self._memory),
            "model_load_time_s": self.load_time_s,
            "packages": dict(self._package_versions),
        }

    def _prepare(self, messages: list[dict[str, Any]]) -> Any:
        from PIL import Image

        images = []
        for message in messages:
            content = message.get("content", [])
            if isinstance(content, str):
                continue
            for item in content:
                if item.get("type") == "image":
                    pixel_image = item.get("image")
                    if not isinstance(pixel_image, Image.Image):
                        raise ModelError("Only Runner-delivered PIL images are accepted, never paths/URLs")
                    images.append(pixel_image.convert("RGB"))
                elif item.get("type") != "text":
                    raise ModelError("Only image and text content are allowed in this single-image harness")
        # Template formatting and pixel preprocessing are separate steps; pixel
        # tensors are never kept in conversation history.
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
        )
        processor_args: dict[str, Any] = {"text": [prompt], "padding": True, "return_tensors": "pt"}
        if images:
            processor_args["images"] = images
        return self.processor(**processor_args)

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Exact prompt length (text + visual tokens + generation prompt)."""
        return int(self._prepare(messages)["input_ids"].shape[-1])

    def generate(self, messages: list[dict[str, Any]]) -> ModelResponse:
        started = time.perf_counter()
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise TimeoutError("Episode wall-clock deadline expired before inference")
        inputs = self._prepare(messages)
        input_tokens = int(inputs["input_ids"].shape[-1])
        if input_tokens > self.max_input_tokens:
            del inputs
            raise ModelError(
                f"Context has {input_tokens} tokens, exceeding declared limit {self.max_input_tokens}; "
                "the agent must bound its context before calling generate"
            )
        for key, tensor in inputs.items():
            if hasattr(tensor, "to"):
                inputs[key] = tensor.to(self.device)
                if inputs[key].is_floating_point():
                    inputs[key] = inputs[key].to(self.model.dtype)
        config = copy.deepcopy(self.generation_config)
        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                del inputs
                raise TimeoutError("Episode deadline expired during image preprocessing")
            config.max_time = remaining
        from transformers import LogitsProcessorList, StoppingCriteriaList

        forcing = LogitsProcessorList([ThinkingBudgetProcessor(self.think_end_id, THINKING_BUDGET, input_tokens)])
        answer_budget = StoppingCriteriaList([AnswerBudgetCriteria(self.think_end_id, self.max_new_tokens, input_tokens)])
        try:
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, generation_config=config, logits_processor=forcing,
                                                stopping_criteria=answer_budget)
            self.torch.cuda.synchronize(self.device)
            new_tokens = generated[:, input_tokens:]
            output_tokens = int(new_tokens.shape[-1])
            thinking_ids, answer_ids, closed, forced = split_thinking_tokens(
                new_tokens[0].tolist(), self.think_end_id, THINKING_BUDGET)
            thinking_text, text = self.processor.batch_decode(
                [thinking_ids, answer_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            details = {"thinking_tokens": len(thinking_ids), "thinking_forced_close": forced,
                       "answer_tokens": len(answer_ids), "thinking_text": thinking_text}
            self._thinking_calls.append({"thinking_closed": closed, **details})
            allocated = int(self.torch.cuda.max_memory_allocated(self.device))
            reserved = int(self.torch.cuda.max_memory_reserved(self.device))
            free, total = self.torch.cuda.mem_get_info(self.device)
            device_used = int(total - free)
            for key, value in (("peak_allocated_mb", allocated), ("peak_reserved_mb", reserved),
                               ("peak_device_used_mb", device_used)):
                value_mb = value / (1024 * 1024)
                self._memory[key] = max(self._memory[key] or 0.0, value_mb)
            response = ModelResponse(
                text=text.lstrip(), input_tokens=input_tokens, output_tokens=output_tokens,
                elapsed_s=time.perf_counter() - started,
                peak_vram_bytes=allocated, peak_reserved_bytes=reserved, device_used_bytes=device_used,
                thinking_stripped=True, **details,
            )
            del generated, new_tokens
            return response
        except self.torch.cuda.OutOfMemoryError as exc:
            raise ModelError("CUDA OOM: record this profile's failure; do not silently quantize or resize") from exc
        finally:
            del inputs


def prefetch_model(model_id: str, revision: str | None = None) -> str:
    """Explicit preparation-only network operation; not an agent-facing tool."""
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"model_id must be a non-empty string, got {model_id!r}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ModelError("Install annotrepair-bench[vlm] to prefetch model weights") from exc
    return snapshot_download(
        repo_id=model_id, revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
    )

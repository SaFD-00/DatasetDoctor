"""CPU tests for the Hugging Face VLM adapter: argument validation, architecture-keyed
box convention, thinking budget forcing, token counting and kernel-path reporting."""

from __future__ import annotations

import importlib.util
import types
import unittest

from PIL import Image

from annotrepair.models import (
    CHAT_TEMPLATE_KWARGS, THINKING_BUDGET, AnswerBudgetCriteria, ModelError, ModelResponse, QwenVLMBackend,
    ThinkingBudgetProcessor, box_format_for, kernel_implementations, reserved_output_tokens, split_thinking_tokens,
    stop_token_ids,
)

HAS_VLM_STACK = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))
needs_vlm_stack = unittest.skipUnless(HAS_VLM_STACK, "needs the [vlm] extra (torch, transformers)")


class BackendArgumentTest(unittest.TestCase):
    def test_invalid_profiles_fail_before_any_gpu_or_import_work(self):
        cases = [{"device": "cpu"}, {"dtype": "float32"}, {"dtype": "int8"},
                 {"attn_implementation": "flash_attention_3"}, {"max_pixels": True},
                 {"min_pixels": 2, "max_pixels": 1}, {"max_new_tokens": 4096, "max_input_tokens": 4096},
                 {"model_id": ""},
                 # 1024 thinking + </think> + 31000 answer tokens >= 32000.
                 {"max_new_tokens": 31000, "max_input_tokens": 32000}]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                QwenVLMBackend(**kwargs)

    def test_decoding_is_fixed_greedy_without_a_repetition_penalty_option(self):
        with self.assertRaises(TypeError):
            QwenVLMBackend(repetition_penalty=1.0)

    def test_box_convention_is_keyed_by_architecture(self):
        self.assertEqual(box_format_for("Qwen3_5ForConditionalGeneration"), "norm1000_xyxy")
        # Only architectures whose convention was measured on GPU are known.
        for architecture in ("Qwen2_5_VLForConditionalGeneration", "Qwen3VLForConditionalGeneration"):
            with self.subTest(architecture), self.assertRaisesRegex(ModelError, "calibration"):
                box_format_for(architecture)

    def test_usage_reports_reserved_and_device_memory(self):
        usage = ModelResponse("x", peak_vram_bytes=2 ** 20, peak_reserved_bytes=2 ** 21,
                              device_used_bytes=2 ** 22).usage()
        self.assertEqual((usage["peak_vram_mb"], usage["peak_reserved_mb"], usage["device_used_mb"]), (1, 2, 4))
        self.assertEqual(set(usage), {"input_tokens", "output_tokens", "elapsed_s", "peak_vram_mb",
                                      "peak_reserved_mb", "device_used_mb"})


class StopTokenTest(unittest.TestCase):
    def test_chat_turn_end_is_a_stop_token_even_if_the_checkpoint_omits_it(self):
        # Qwen3.5-4B: config EOS <|endoftext|>=248044, tokenizer EOS <|im_end|>=248046.
        self.assertEqual(stop_token_ids(248044, 248046), [248044, 248046])
        self.assertEqual(stop_token_ids([1, 2], 2), [1, 2])
        self.assertEqual(stop_token_ids(None, 7), [7])
        with self.assertRaises(ModelError):
            stop_token_ids(None, None)


class ThinkingTest(unittest.TestCase):
    def test_chat_template_enables_thinking_and_count_matches_processor(self):
        captured = {}

        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                captured.clear()
                captured.update(kwargs)
                return "prompt"

            def __call__(self, text, images=None, **kwargs):
                captured["images"] = images
                return {"input_ids": types.SimpleNamespace(shape=(1, 7 + 3 * len(images or [])))}

        backend = QwenVLMBackend.__new__(QwenVLMBackend)
        backend.processor = FakeProcessor()
        messages = [{"role": "user", "content": [{"type": "text", "text": "hi"},
                                                 {"type": "image", "image": Image.new("RGB", (4, 4))}]}]
        self.assertEqual(backend.count_tokens(messages), 10)
        self.assertEqual(CHAT_TEMPLATE_KWARGS, {"enable_thinking": True})
        self.assertEqual({k: v for k, v in captured.items() if k != "images"},
                         {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True})
        self.assertEqual(len(captured["images"]), 1)
        with self.assertRaises(ModelError):
            backend.count_tokens([{"role": "user", "content": [{"type": "image", "image": "/etc/passwd"}]}])

    def test_budget_and_output_reservation(self):
        self.assertEqual(THINKING_BUDGET, 1024)
        self.assertEqual(reserved_output_tokens(1024), 1024 + 1 + 1024)
        self.assertEqual(reserved_output_tokens(8), 1033)

    def test_generated_tokens_split_at_the_first_think_end(self):
        end = 9
        self.assertEqual(split_thinking_tokens([1, 2, end, 3, end, 4], end, 1024), ([1, 2], [3, end, 4], True, False))
        self.assertEqual(split_thinking_tokens([1, 2, end, 3], end, 2), ([1, 2], [3], True, True))
        self.assertEqual(split_thinking_tokens([1, 2, 3], end, 2), ([1, 2, 3], [], False, False))
        self.assertEqual(split_thinking_tokens([end], end, 2), ([], [], True, False))

    def test_think_end_token_requires_one_token_and_an_opened_block(self):
        def backend_with(ids, prompt):
            backend = QwenVLMBackend.__new__(QwenVLMBackend)
            backend.processor = types.SimpleNamespace(
                tokenizer=types.SimpleNamespace(encode=lambda text, add_special_tokens: ids),
                apply_chat_template=lambda messages, **kwargs: prompt)
            return backend

        self.assertEqual(backend_with([248069], "<|im_start|>assistant\n<think>\n")._think_end_token(), 248069)
        with self.assertRaisesRegex(ModelError, "single token"):
            backend_with([1, 2], "<think>\n")._think_end_token()
        with self.assertRaisesRegex(ModelError, "opened <think>"):
            backend_with([7], "<|im_start|>assistant\n<think>\n\n</think>\n\n")._think_end_token()


# Fake vocabulary: 0 = end of turn (special), 1 = </think>.
EOS, END, NL, JSON, HMM, OTHER = 0, 1, 2, 3, 4, 5
PIECES = {EOS: "<|im_end|>", END: "</think>", NL: "\n\n", JSON: '{"a":1}', HMM: "hmm ", OTHER: "x"}
# The prompt holds a closed think block from history; only generated tokens may count.
PROMPT_IDS = [OTHER, END, NL, OTHER]


class FakeTokenizerProcessor:
    image_processor = types.SimpleNamespace()

    def __init__(self):
        self.template_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return "prompt"

    def __call__(self, text, **kwargs):
        import torch
        return {"input_ids": torch.tensor([PROMPT_IDS])}

    def batch_decode(self, sequences, skip_special_tokens, clean_up_tokenization_spaces):
        rows = [row.tolist() if hasattr(row, "tolist") else row for row in sequences]
        return ["".join(PIECES[t] for t in row if not (skip_special_tokens and t == EOS)) for row in rows]


class ScriptedGreedyModel:
    """Greedy decoding over a scripted preferred token per step, applying the
    real logits processors and stopping criteria as transformers does."""

    def __init__(self, script):
        import torch
        self.script, self.dtype, self.calls = script, torch.float32, []

    def generate(self, input_ids, generation_config, **kwargs):
        import torch
        self.calls.append({"keys": sorted(["input_ids", "generation_config", *kwargs]),
                           "max_new_tokens": generation_config.max_new_tokens})
        processors, criteria = kwargs.get("logits_processor"), kwargs.get("stopping_criteria")
        ids = input_ids
        for step in range(generation_config.max_new_tokens):
            scores = torch.zeros((1, len(PIECES)))
            scores[0, self.script[step] if step < len(self.script) else EOS] = 1.0
            if processors is not None:
                scores = processors(ids, scores)
            ids = torch.cat([ids, scores.argmax(dim=-1)[:, None]], dim=-1)
            if int(ids[0, -1]) in generation_config.eos_token_id:
                break
            if criteria is not None and bool(criteria(ids, scores).all()):
                break
        return ids


def fake_backend(script, *, max_new_tokens=1024):
    """QwenVLMBackend without weights: the attributes its constructor sets, with fakes."""
    import torch
    import transformers

    backend = QwenVLMBackend.__new__(QwenVLMBackend)
    backend.max_new_tokens, backend.max_input_tokens = max_new_tokens, 32768
    backend.reserved_output_tokens = reserved_output_tokens(max_new_tokens)
    backend.think_end_id = END
    backend.processor = FakeTokenizerProcessor()
    backend.model = ScriptedGreedyModel(script)
    backend.model.generation_config = transformers.GenerationConfig()
    backend.generation_config = transformers.GenerationConfig(
        max_new_tokens=backend.reserved_output_tokens, do_sample=False, num_beams=1, eos_token_id=[EOS],
        pad_token_id=EOS)
    backend.device = torch.device("cpu")
    backend.torch = types.SimpleNamespace(inference_mode=torch.inference_mode, cuda=types.SimpleNamespace(
        synchronize=lambda device: None, reset_peak_memory_stats=lambda device: None,
        max_memory_allocated=lambda device: 0, max_memory_reserved=lambda device: 0,
        mem_get_info=lambda device: (0, 0), get_device_name=lambda device: "fake",
        OutOfMemoryError=torch.cuda.OutOfMemoryError))
    for name, value in {"model_id": "fake", "revision": None, "resolved_revision": "0" * 40,
                        "architecture": "Qwen3_5ForConditionalGeneration", "model_type": "qwen3_5",
                        "box_format": "norm1000_xyxy", "min_pixels": 1, "max_pixels": 2, "pixel_probe": {},
                        "attn_implementation": "sdpa", "layer_types": {}, "kernels": {}, "load_time_s": 0.0,
                        "_package_versions": {}}.items():
        setattr(backend, name, value)
    backend.reset_episode()
    return backend


MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "audit"}]}]


@needs_vlm_stack
class BudgetForcingTest(unittest.TestCase):
    def test_processor_forces_close_only_at_budget_and_ignores_the_prompt(self):
        import torch
        processor = ThinkingBudgetProcessor(END, 3, len(PROMPT_IDS))
        scores = torch.zeros((1, len(PIECES)))
        scores[0, HMM] = 1.0
        before = torch.tensor([PROMPT_IDS + [HMM, HMM]])
        self.assertTrue(torch.equal(processor(before, scores), scores))
        forced = processor(torch.tensor([PROMPT_IDS + [HMM] * 3]), scores)
        self.assertEqual(int(forced.argmax(dim=-1)), END)
        self.assertTrue(torch.isinf(forced[0, [t for t in PIECES if t != END]]).all())
        closed = torch.tensor([PROMPT_IDS + [HMM, END, NL]])
        self.assertTrue(torch.equal(processor(closed, scores), scores))

    def test_answer_criteria_counts_tokens_after_the_generated_close(self):
        import torch
        criteria = AnswerBudgetCriteria(END, 2, len(PROMPT_IDS))
        stops = [bool(criteria(torch.tensor([PROMPT_IDS + generated]), None)[0]) for generated in
                 ([HMM] * 9, [HMM, END, NL], [HMM, END, NL, JSON], [END, NL, JSON, END])]
        self.assertEqual(stops, [False, False, True, True])

    def test_forced_close_at_budget_returns_only_the_answer(self):
        # The model would think forever; </think> is forced after exactly 1024 thinking tokens.
        backend = fake_backend([HMM] * 1025 + [NL, JSON, EOS])
        response = backend.generate(MESSAGES)
        self.assertEqual(response.text, '{"a":1}')
        self.assertEqual((response.thinking_tokens, response.thinking_forced_close, response.answer_tokens),
                         (1024, True, 3))
        self.assertEqual(response.output_tokens, 1024 + 1 + 3)
        self.assertEqual(response.input_tokens, len(PROMPT_IDS))
        self.assertTrue(response.thinking_stripped)
        self.assertEqual(response.thinking_text, "hmm " * 1024)
        self.assertNotIn("hmm", response.text)
        self.assertEqual(backend.model.calls, [{"keys": ["generation_config", "input_ids", "logits_processor",
                                                         "stopping_criteria"], "max_new_tokens": 2049}])
        self.assertEqual(backend.processor.template_kwargs,
                         {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True})

    def test_natural_close_before_budget_is_not_forced(self):
        backend = fake_backend([HMM, HMM, END, NL, JSON, EOS])
        response = backend.generate(MESSAGES)
        self.assertEqual((response.text, response.thinking_tokens, response.thinking_forced_close,
                          response.answer_tokens, response.output_tokens), ('{"a":1}', 2, False, 3, 6))
        self.assertEqual(response.thinking_text, "hmm hmm ")

    def test_answer_after_think_end_is_limited_to_max_new_tokens(self):
        backend = fake_backend([HMM, END] + [OTHER] * 50, max_new_tokens=8)
        response = backend.generate(MESSAGES)
        self.assertEqual((response.thinking_tokens, response.answer_tokens, response.output_tokens), (1, 8, 10))
        self.assertEqual(response.text, "x" * 8)

    def test_unclosed_thinking_yields_an_empty_answer(self):
        backend = fake_backend([HMM, HMM, EOS])
        response = backend.generate(MESSAGES)
        self.assertEqual((response.text, response.thinking_tokens, response.thinking_forced_close,
                          response.answer_tokens), ("", 3, False, 0))
        self.assertFalse(backend.metadata()["thinking_calls"][0]["thinking_closed"])

    def test_metadata_reports_budget_and_per_call_thinking(self):
        backend = fake_backend([HMM] * 1025 + [JSON, EOS])
        backend.generate(MESSAGES)
        backend.model.script = [HMM, END, JSON, EOS]
        backend.generate(MESSAGES)
        metadata = backend.metadata()
        self.assertEqual({k: metadata[k] for k in ("thinking_budget", "reserved_output_tokens",
                                                   "chat_template_kwargs", "max_new_tokens", "thinking_forced_closes")},
                         {"thinking_budget": 1024, "reserved_output_tokens": 2049,
                          "chat_template_kwargs": {"enable_thinking": True}, "max_new_tokens": 1024,
                          "thinking_forced_closes": 1})
        self.assertEqual(metadata["generation"]["explicit"]["max_new_tokens"], 2049)
        self.assertEqual([{k: v for k, v in call.items() if k != "thinking_text"} for call in metadata["thinking_calls"]],
                         [{"thinking_closed": True, "thinking_tokens": 1024, "thinking_forced_close": True,
                           "answer_tokens": 2},
                          {"thinking_closed": True, "thinking_tokens": 1, "thinking_forced_close": False,
                           "answer_tokens": 2}])
        self.assertEqual(metadata["thinking_calls"][1]["thinking_text"], "hmm ")
        backend.reset_episode()
        self.assertEqual((backend.metadata()["thinking_calls"], backend.metadata()["thinking_forced_closes"]), ([], 0))


class KernelReportTest(unittest.TestCase):
    def test_reports_fused_and_reference_paths(self):
        def wrap(func_name, implementation, torch_function):
            def wrapped(*args):
                return implementation, torch_function, func_name
            return wrapped

        def reference():
            pass

        def fused():
            pass

        module = types.SimpleNamespace(
            slow=wrap("chunk_gated_delta_rule", reference, reference),
            fast=wrap("causal_conv1d_fn", fused, reference),
            plain=lambda: None,
        )
        self.assertEqual(kernel_implementations(module), {
            "causal_conv1d_fn": f"{__name__}.KernelReportTest.test_reports_fused_and_reference_paths.<locals>.fused",
            "chunk_gated_delta_rule": "torch_reference",
        })


if __name__ == "__main__":
    unittest.main()

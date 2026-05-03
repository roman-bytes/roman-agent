"""
Model loader and inference for the roman-agent API.

Load order:
  1. If ../model/merged/ exists → load fine-tuned model with Unsloth
  2. Else if ../model/lora_adapters/ exists → load base + LoRA adapters
  3. Else → load base Llama 3.1 with a system prompt built from knowledge_base.md
"""

import os
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).parent.parent / "model"
KNOWLEDGE_BASE = Path(__file__).parent.parent / "data" / "knowledge_base.md"
BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

_model = None
_tokenizer = None
_is_fine_tuned = False
_device = "cuda" if torch.cuda.is_available() else "cpu"

FALLBACK_SYSTEM_PROMPT = """You are Roman's personal AI agent. Roman is a software developer \
(roman-bytes on GitHub). Answer questions about him based on what you know from your training. \
Be direct, friendly, and honest. If you don't know something specific about Roman, say so."""


def _build_system_prompt_from_kb() -> str:
    if KNOWLEDGE_BASE.exists():
        kb_text = KNOWLEDGE_BASE.read_text()
        return (
            "You are Roman's personal AI agent. Use the following knowledge base to answer "
            "questions about Roman accurately and in his voice. Be direct and friendly.\n\n"
            f"--- KNOWLEDGE BASE ---\n{kb_text}\n--- END KNOWLEDGE BASE ---"
        )
    return FALLBACK_SYSTEM_PROMPT


def _load_fine_tuned(path: Path):
    from unsloth import FastLanguageModel

    print(f"Loading fine-tuned model from {path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(path),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer, True


def _load_base_with_lora(adapters_path: Path):
    from unsloth import FastLanguageModel

    print(f"Loading base model + LoRA adapters from {adapters_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    model.load_adapter(str(adapters_path))
    FastLanguageModel.for_inference(model)
    return model, tokenizer, True


def _load_base_only():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"No fine-tuned model found. Loading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
        device_map="auto",
    )
    return model, tokenizer, False


def load_model():
    global _model, _tokenizer, _is_fine_tuned

    merged_path = MODEL_DIR / "merged"
    adapters_path = MODEL_DIR / "lora_adapters"

    try:
        if merged_path.exists():
            _model, _tokenizer, _is_fine_tuned = _load_fine_tuned(merged_path)
        elif adapters_path.exists():
            _model, _tokenizer, _is_fine_tuned = _load_base_with_lora(adapters_path)
        else:
            _model, _tokenizer, _is_fine_tuned = _load_base_only()
    except ImportError:
        # Unsloth not installed — fall back to plain transformers
        _model, _tokenizer, _is_fine_tuned = _load_base_only()

    print(f"Model loaded. Fine-tuned: {_is_fine_tuned} | Device: {_device}")


def get_model_name() -> str:
    if _is_fine_tuned:
        return "roman-agent-llama-3.1-8b-ft"
    return BASE_MODEL


def is_fine_tuned() -> bool:
    return _is_fine_tuned


def generate(messages: list[dict], max_tokens: int = 512, temperature: float = 0.7) -> str:
    """
    messages: list of {"role": str, "content": str}
    Returns the assistant's reply as a plain string.
    """
    if _model is None or _tokenizer is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    # Prepend system prompt if not already present
    if not messages or messages[0]["role"] != "system":
        system_prompt = _build_system_prompt_from_kb() if not _is_fine_tuned else (
            "You are Roman's personal AI agent. Answer questions about Roman accurately and "
            "in his voice. Be direct, friendly, and honest."
        )
        messages = [{"role": "system", "content": system_prompt}] + messages

    input_ids = _tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(_device)

    with torch.no_grad():
        output_ids = _model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=_tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][input_ids.shape[-1]:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

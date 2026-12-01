"""Model loading shared by train.py and eval.py. Needs the GPU environment from pyproject.toml."""
try:
    import unsloth  # noqa: F401  must precede transformers/peft so its patches apply
except ImportError:
    pass

MAX_SEQ = 256


def load(base, backend="unsloth"):
    """Return (model, tokenizer) in bf16, no quantisation. Unsloth is imported before transformers on purpose."""
    if backend == "unsloth":
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(
            model_name=base, max_seq_length=MAX_SEQ, load_in_4bit=False, load_in_16bit=True, full_finetuning=False)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0})
        tok = AutoTokenizer.from_pretrained(base)
    # Qwen3.5 is a vision-language model, so Unsloth may hand back a processor wrapping the tokenizer.
    tok = getattr(tok, "tokenizer", tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def prompt_text(tok, messages):
    """Chat prompt ending in the empty think block, so the model answers straight away (thinking off)."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

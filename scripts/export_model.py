"""
Export the fine-tuned model to GGUF format for CPU inference with llama.cpp / Ollama.

Prerequisites:
    pip install unsloth llama-cpp-python

Usage:
    python scripts/export_model.py
    python scripts/export_model.py --quantization q4_k_m --out model/roman-agent.gguf
"""

import argparse
from pathlib import Path


MERGED_DIR = Path(__file__).parent.parent / "model" / "merged"
DEFAULT_OUT = Path(__file__).parent.parent / "model" / "roman-agent.gguf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(MERGED_DIR), help="Path to merged HF model")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output .gguf path")
    parser.add_argument(
        "--quantization",
        default="q4_k_m",
        choices=["f16", "q8_0", "q4_k_m", "q5_k_m", "q3_k_m"],
        help="GGUF quantization level (q4_k_m is a good default)",
    )
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)

    if not src.exists():
        print(f"Merged model not found at {src}")
        print("Run training/train.py first to produce a merged model.")
        return

    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        from unsloth import FastLanguageModel

        print(f"Loading merged model from {src}...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(src),
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=False,
        )

        print(f"Exporting to GGUF ({args.quantization}) → {out}")
        model.save_pretrained_gguf(
            str(out.with_suffix("")),
            tokenizer,
            quantization_method=args.quantization,
        )
        print(f"\nExport complete: {out}")

    except ImportError:
        print("Unsloth not installed. Falling back to llama.cpp conversion script.")
        _convert_with_llamacpp(src, out, args.quantization)


def _convert_with_llamacpp(src: Path, out: Path, quant: str):
    """
    Fallback: use llama.cpp's convert_hf_to_gguf.py if Unsloth isn't available.
    Requires llama.cpp to be cloned alongside this project.
    """
    import subprocess, sys

    llamacpp = Path(__file__).parent.parent.parent / "llama.cpp"
    convert_script = llamacpp / "convert_hf_to_gguf.py"

    if not convert_script.exists():
        print(f"llama.cpp not found at {llamacpp}")
        print("Clone it: git clone https://github.com/ggerganov/llama.cpp")
        return

    fp16_out = out.with_suffix(".fp16.gguf")
    print(f"Step 1/2: Converting to FP16 GGUF...")
    subprocess.run(
        [sys.executable, str(convert_script), str(src), "--outfile", str(fp16_out)],
        check=True,
    )

    quantize_bin = llamacpp / "quantize"
    if quantize_bin.exists():
        print(f"Step 2/2: Quantizing to {quant}...")
        subprocess.run(
            [str(quantize_bin), str(fp16_out), str(out), quant.upper()],
            check=True,
        )
        fp16_out.unlink(missing_ok=True)
        print(f"\nExport complete: {out}")
    else:
        print(f"quantize binary not found. Build llama.cpp first (make quantize).")
        print(f"FP16 model saved at: {fp16_out}")


if __name__ == "__main__":
    main()

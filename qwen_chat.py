"""Chat with a local Qwen checkpoint from a terminal."""

import argparse
from pathlib import Path


def read_message() -> str:
    message = input("You> ").strip()
    if message != "/paste":
        return message

    print("Paste your message, then type /send on its own line.")
    lines = []
    while (line := input()) != "/send":
        lines.append(line)
    return "\n".join(lines).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen checkpoint directory.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum tokens per reply.")
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error(f"model directory not found: {args.model_dir}")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading {args.model_dir} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), dtype=dtype, local_files_only=True
    ).to(device).eval()
    generation = GenerationConfig(
        do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    set_seed(0)

    history = []
    print("/paste for multiline input, /reset for a fresh chat, /quit to exit.")
    try:
        while True:
            message = read_message()
            if message == "/quit":
                break
            if message == "/reset":
                history.clear()
                print("Chat reset.")
                continue
            if not message:
                continue

            history.append({"role": "user", "content": message})
            inputs = tokenizer.apply_chat_template(
                history, add_generation_prompt=True, enable_thinking=False,
                tokenize=True, return_dict=True, return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                output = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
            reply_tokens = output[0, inputs["input_ids"].shape[1]:]
            reply = tokenizer.decode(reply_tokens, skip_special_tokens=True).strip()
            history.append({"role": "assistant", "content": reply})
            print(f"\nQwen> {reply}\n", flush=True)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()

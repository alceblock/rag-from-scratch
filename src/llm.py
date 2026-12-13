# ------------------------------------------ Qwen/Qwen2.5-0.5B-Instruct
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)
from src.config import LLM_MODEL, DO_DEBUG

_tokenizer = None
_model = None

def load_llm():
    global _tokenizer, _model

    if _model is None:
        print(f"Loading model: {LLM_MODEL}")

        _tokenizer = AutoTokenizer.from_pretrained(
            LLM_MODEL
        )

        _model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL,
            torch_dtype=torch.float32,
            # dtype=torch.bfloat16, # <--------
            device_map="cpu",
        )

        _model.eval()

        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token

        _model.generation_config.pad_token_id = (
            _tokenizer.pad_token_id
        )

        if DO_DEBUG:
            print("\n--- MODEL DEVICE ---")
            print(next(_model.parameters()).device)

            print("\n--- MODEL EMBEDDING DEVICE ---")
            print(_model.get_input_embeddings().weight.device)

            print("\n--- GENERATION CONFIG ---")
            print("EOS:", _model.generation_config.eos_token_id)
            print("PAD:", _model.generation_config.pad_token_id)

        print("\nModel loaded.")

    return _tokenizer, _model


def generate_response(messages, max_new_tokens=80): # 512 <-----

    tokenizer, model = load_llm()

    # 1 - Apply conversational format
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    # 2 - Move inputs to cpu
    inputs = {
        key: value.to("cpu")
        for key, value in inputs.items()
    }

    # 3 - Generate answer
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    # 4 - Remove prompt's tokens
    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[0][input_length:]

    # 5 - Converts token into text
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()

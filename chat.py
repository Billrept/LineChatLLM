#! /usr/bin/env python3

from mlx_lm import load, generate
import os
import re

def clean_response(text):
    text = re.sub(r'(.)\1{6,}', r'\1\1\1\1\1\1', text)
    
    lines = text.split('\n')
    seen_lines = []
    last_line = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line != last_line:
            seen_lines.append(line)
            last_line = line
            
    return '\n'.join(seen_lines)

# Path to the base model
MODEL_PATH = "typhoon-ai/llama3.2-typhoon2-3b-mlx-4bit"  # Updated to HuggingFace ID or set local path
ADAPTER_PATH = "./adapters_v7"

print("Loading model...")
model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)
print("Model loaded!\n")

def chat(user_input: str, max_tokens: int = 256) -> str:
    """Generate a response from the fine-tuned model."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant. You speak casually."},
        {"role": "user", "content": user_input}
    ]
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    response = generate(
        model, 
        tokenizer, 
        prompt=prompt, 
        max_tokens=max_tokens,
        verbose=False
    )
    return clean_response(response)

if __name__ == "__main__":
    print("=" * 50)
    print("AI persona (Type 'quit' to exit)")
    print("=" * 50)
    
    while True:
        user_input = input("\n User: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Out!")
            break
        
        if not user_input:
            continue
            
        response = chat(user_input)
        print(f" Assistant: {response}")

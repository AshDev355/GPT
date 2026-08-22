import torch
import torch.nn as nn
from torch.nn import functional as F

# Import or paste your BigramLanguageModel / GPT class and encode/decode setup here
# Make sure hyperparameters match v2.py (n_embd, n_head, n_layer, block_size, etc.)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. Load data metadata for vocabulary setup
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])

# 2. Re-instantiate model structure and load saved weights
model = GPTLanguageModel() # Use your exact class name from v2.py
model.load_state_dict(torch.load('model.pt', map_location=device))
model.to(device)
model.eval()

# 3. Interactive Bot Loop
print("\n--- GPT BOT READY! (Type 'exit' to quit) ---\n")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'exit':
        break
        
    if not user_input.strip():
        continue

    # Encode user prompt into tokens
    context = torch.tensor([encode(user_input)], dtype=torch.long, device=device)
    
    # Generate completion
    with torch.no_grad():
        generated_ids = model.generate(context, max_new_tokens=200)[0].tolist()
        
    print(f"\nBot:\n{decode(generated_ids)}\n")
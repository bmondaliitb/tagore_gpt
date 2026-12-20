"""Continue a prompt by sampling the next character repeatedly."""
import argparse
import unicodedata
import torch
from model import GPT

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="runs/main/best.pt")
parser.add_argument("--prompt", default="আকাশে")
parser.add_argument("--length", type=int, default=300)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
if not args.prompt or args.temperature <= 0 or args.length < 0:
    parser.error("Use a nonempty prompt, positive temperature and nonnegative length")

torch.set_num_threads(1)
state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
model = GPT(**state["config"])
model.load_state_dict(state["weights"])
model.eval()
chars = state["chars"]
ids = {c: i for i, c in enumerate(chars, 2)}
prompt = unicodedata.normalize("NFC", args.prompt)
unknown = set(prompt) - ids.keys()
if unknown:
    parser.error(f"Characters outside the training vocabulary: {sorted(unknown)}")
tokens = [ids[c] for c in prompt]
torch.manual_seed(args.seed)
with torch.inference_mode():
    for _ in range(args.length):
        x = torch.tensor([tokens[-model.context:]])
        logits = model(x)[0, -1] / args.temperature
        logits[0] = -torch.inf
        token = torch.multinomial(logits.softmax(dim=0), 1).item()
        if token == 1:
            break
        tokens.append(token)
print("".join(chars[i - 2] for i in tokens))

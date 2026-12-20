"""Sample windows, predict the next character, and save the best validation model."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GPT


def batch(stream, size, context, generator=None):
    starts = torch.randint(len(stream) - context, (size,), generator=generator)
    windows = stream[starts[:, None] + torch.arange(context + 1)]
    return windows[:, :-1], windows[:, 1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run", default="main")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_every) < 1:
        parser.error("steps, batch and eval-every must be positive")
    torch.manual_seed(42)
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    data = torch.load("data/tokens.pt", weights_only=True, map_location="cpu")
    config = dict(vocab=len(data["chars"]) + 2)
    if args.tiny:
        config.update(context=64, width=64, layers=2)
    model = GPT(**config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print(sum(p.numel() for p in model.parameters()), "parameters on", args.device)
    folder = Path("runs") / args.run
    folder.mkdir(parents=True, exist_ok=False)

    def loss(split, rng=None):
        x, y = batch(data[split], args.batch, model.context, rng)
        logits = model(x.to(args.device))
        return F.cross_entropy(logits.flatten(0, 1), y.to(args.device).flatten())

    @torch.no_grad()
    def evaluate(split):
        # Repeat the same sampled windows at each evaluation.
        rng = torch.Generator().manual_seed(123)
        return torch.stack([loss(split, rng) for _ in range(8)]).mean().item()

    best = float("inf")
    with (folder / "loss.csv").open("w") as log:
        print("step,train,valid", file=log)
        for step in range(args.steps + 1):
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                train, valid = evaluate("train"), evaluate("valid")
                print(f"{step:5d} train {train:.4f} valid {valid:.4f}", flush=True)
                print(step, train, valid, sep=",", file=log, flush=True)
                if valid < best:
                    best = valid
                    torch.save(dict(config=config, chars=data["chars"], weights=model.state_dict(),
                                    step=step, valid=valid), folder / "best.pt")
                model.train()
            if step == args.steps:
                break
            optimizer.zero_grad(set_to_none=True)
            loss("train").backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


if __name__ == "__main__":
    main()

"""Bits per byte of a pretrained model on fixed held-out evaluation sets (3 pretraining texts, 3 solution sets).

Usage: python -m scripts.eval_bpb --run A1
Output: results/<run>_bpb.json
"""

import argparse, json, os, torch
from nanochat.checkpoint_manager import load_model
from nanochat.tokenizer import get_token_bytes
from nanochat.loss_eval import evaluate_bpb
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.common import get_base_dir
from tasks.customjson import CustomJSON

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True, help="model tag, ex. A1")
parser.add_argument("--tokens", type=int, default=1_000_000, help="tokens evaluated per pretraining text")
parser.add_argument("--batch", type=int, default=8, help="sequences per batch for pretraining texts")
parser.add_argument("--convs", type=int, default=1000, help="max conversations evaluated per SFT source")
args = parser.parse_args()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model, tokenizer, _ = load_model("base", device, phase="eval", model_tag=args.run)
token_bytes = get_token_bytes(device=device)
T = model.config.sequence_len
steps = args.tokens // (args.batch * T)


def conversation_batches(source, max_convs):
    root = os.path.join(get_base_dir(), "data", "sft", source)
    batches = []
    for split in ["val", "train"]:
        path = os.path.join(root, f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        task = CustomJSON(path)
        for i in range(task.num_examples()):
            if len(batches) >= max_convs:
                return batches
            ids, mask = tokenizer.render_conversation(task.get_example(i), max_tokens=T + 1)
            targets = [t if m == 1 else -1 for t, m in zip(ids[1:], mask[1:])]
            if all(t == -1 for t in targets):
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.int32, device=device)
            y = torch.tensor([targets], dtype=torch.int64, device=device)
            batches.append((x, y))
    return batches


results = {}

for source in ["fineweb", "finemath", "codeparrot"]:
    try:
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, args.batch, T, split="val", mixture=[(source, 1.0)], device=device)
        results[source] = evaluate_bpb(model, loader, steps, token_bytes)
        print(f"{source:12s} {results[source]:.4f} bpb")
    except AssertionError as e:
        print(f"{source:12s} ignored : {e}")

for source in ["gsm8k", "tinygsm", "mbpp"]:
    batches = conversation_batches(source, args.convs)
    if not batches:
        print(f"{source:12s} ignored : no conversations")
        continue
    results[source] = evaluate_bpb(model, batches, len(batches), token_bytes)
    print(f"{source:12s} {results[source]:.4f} bpb  ({len(batches)} conversations)")

os.makedirs("results", exist_ok=True)
path = f"results/{args.run}_bpb.json"
with open(path, "w") as f:
    json.dump(results, f, indent=2)
print("Wrote :", path)
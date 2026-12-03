#!/usr/bin/env python
"""Q4/Q8 -- Pythia LLM ladder residual-stream extraction (ViT-analogue; same tokens/order to every rung)."""
import argparse, os
import numpy as np
import torch

LADDER = {"pythia_70m": "EleutherAI/pythia-70m", "pythia_160m": "EleutherAI/pythia-160m",
          "pythia_410m": "EleutherAI/pythia-410m", "pythia_1b": "EleutherAI/pythia-1b",
          "pythia_1p4b": "EleutherAI/pythia-1.4b", "pythia_2p8b": "EleutherAI/pythia-2.8b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, choices=list(LADDER))
    ap.add_argument("--dataset", default="NeelNanda/pile-10k")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--n-match", type=int, default=10000)
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-dir", default="activations_llm")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import filelock
    filelock.FileLock = filelock.SoftFileLock
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    hf = LADDER[args.key]
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=dt).eval().to(dev)
    Lyr = model.config.num_hidden_layers
    li = int(round(float(args.rho) * Lyr))
    need = 8 * args.seqlen if args.smoke else (args.n_match + args.n_train)
    print(f"== {args.key} ({hf}) layers={Lyr} take hidden_states[{li}] on {dev}/{dt} need~{need} ==", flush=True)
    if args.smoke:
        texts = ["The quick brown fox jumps over the lazy dog. " * 20] * 8
    else:
        from datasets import load_dataset
        texts = load_dataset(args.dataset, split="train")["text"]

    @torch.no_grad()
    def run(bt):
        enc = tok(bt, return_tensors="pt", truncation=True, max_length=args.seqlen, padding="max_length")
        ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        h = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[li]
        return h[am.bool()].float().cpu().numpy().astype(np.float16)

    buf, got, batch = [], 0, []
    for t in texts:
        if not t or not t.strip():
            continue
        batch.append(t)
        if len(batch) == args.batch:
            v = run(batch); buf.append(v); got += len(v); batch = []
            if got >= need:
                break
    if batch and got < need:
        v = run(batch); buf.append(v); got += len(v)
    X = np.concatenate(buf, 0)[:need]
    n_match = 8 if args.smoke else args.n_match
    val, train = X[:n_match], X[n_match:]
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"acts_{args.key}{'_smoke' if args.smoke else ''}.npz")
    np.savez_compressed(path, **{f"val_rho{args.rho}": val, f"train_rho{args.rho}": train})
    print(f"OK {args.key}: d={X.shape[1]} val={val.shape} train={train.shape} saved {path}", flush=True)


if __name__ == "__main__":
    main()

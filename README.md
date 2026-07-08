# Transformers.shortcut

`Transformers.shortcut` is a Cherri project aimed at a pure-Shortcut
educational micro-GPT on a tiny text corpus.

## Goal

- Train a real character-level micro-GPT in pure Cherri
- Keep embeddings, causal self-attention, MLP, logits, and checkpointed weights
- Support simple next-token inference after training
- Explore what a true transformer can look like inside Shortcuts

## Current status

The repo is in transition from the previously working bigram shortcut toward a
real pure-Cherri micro-GPT. The current source metadata and config now target
the transformer architecture, but the executable main flow still needs to be
rewired from bigram logic to full transformer math.

## Important implementation note

This project intentionally prioritizes “real transformer mechanics in
Shortcuts” over practicality. That means the Cherri source may become large,
fragile, or compiler-hostile as the transformer path is built out.

## Files

- `main.cherri`: entrypoint
- `src/*.cherri`: module layout matching the implementation plan
- `tools/cherri/cherri`: local compiler binary

## Compile

```bash
./tools/cherri/cherri main.cherri --skip-sign
```

The checked-in compiler binary was built locally from the Cherri source tree so
the project can be recompiled without assuming a global `cherri` install.

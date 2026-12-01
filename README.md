# Snake Brain

Train a small transformer to play Snake, read its mind, and then change what it's thinking.

**Core question:** does the model plan ahead, and can we find (and edit) the plan inside it?

## Roadmap
0. Setup
1. Game, planning teacher and dataset
2. Train the transformer
3. Does it know the board? (linear probes and edits)
4. How does it remember its tail? (attention and ablation)
5. Does it represent the future? (future-position probes and controls)
6. Change the plan (steering and fake food)
7. Browser demo and write-up

## Quickstart
```
uv sync
uv run python scripts/check_setup.py
```

See `NOTES.md` for the lab notebook.

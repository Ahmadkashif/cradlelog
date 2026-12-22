# Cradlelog

Hands-free logging for infant-room teachers: say it, and the feed is logged.

P7 of a 20-build voice AI portfolio: **Wake Word on a CPU**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Infant-room teachers at childcare centres; directors pay per room.

**The problem, in their words** (paraphrased from research notes): "I can't log a bottle feed while I'm holding the baby."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p07_wakeword demo
./vl -m pytest p07_wakeword -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p07.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

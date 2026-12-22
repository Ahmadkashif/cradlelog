# Cradlelog

Hands-free logging for infant-room teachers: say it, and the feed is logged.

P7 of the voice AI study track: **Wake Word on a CPU**. Private repo.

**Customer:** Infant-room teachers at childcare centres; directors pay per room.

**Their pain:** "I can't log a bottle feed while I'm holding the baby."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p07_wakeword demo
./vl -m pytest p07_wakeword -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p07.html`
- `CLAUDE.md`: the rules the building agent follows.

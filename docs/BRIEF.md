# Customer brief: P7 Wake Word on a CPU (Cradlelog)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Fits the spec

**Customer:** Infant-room teachers at childcare centres; directors pay per room

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "I can't log a bottle feed while I'm holding the baby."

**Evidence:** Unsourced (model-written). Research vault entry `niches/childcare-centers/infant-toddler-rooms/build.md`.

## What changes in the build

- The 12-class Speech Commands model stays as specced.
- The false-accept test adds nursery noise (ESC-50 crying baby and laughing) to the background stream.
- On a detection, the demo appends a timestamped log line, for example "feed logged 10:42".
- Stretch: a custom keyword such as "bottle" from a few dozen of your own recordings plus TTS voices, flagged as small data.

## The demo you show

The hold-the-baby scenario: say the wake word and a command, a log line prints, then false accepts are counted over an hour of crying-baby noise.

## The number that answers the pain

False accepts per hour in nursery noise at the chosen threshold, the miss rate, and int8 latency per window.

## Interview line

> In a room with a crying baby, false accepts per hour decide whether the teachers keep the device switched on.

## Limits and guardrails

- "Feeding", "diaper" and "nap" are not in Speech Commands, so any custom-word result rests on small data.
- Use no recordings of real children.
- The $100-200 a month per room and the 60-120 minutes a day saved are unsourced. ESC-50 is non-commercial.

# Cradlelog

Hands-free logging for infant-room teachers: say it, and the feed is logged.

P7 of a 20-build voice AI portfolio: **Wake Word on a CPU**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Infant-room teachers at childcare centres; directors pay per room.

**The problem, in their words** (paraphrased from research notes): "I can't log a bottle feed while I'm holding the baby."

**Status:** Built. It is quiet around crying babies. It wakes far too often while adults talk, so it is not ready for a real room.

## Results

Say "marvin, go" and the log gets `feed logged 10:42`.

| Nobody says "marvin" | Hours | False accepts per hour | 95% interval |
|---|---|---|---|
| Crying and laughing (ESC-50, held-out clips) | 1 | **1.0** | 0.03 to 5.6 |
| **People reading aloud** (LibriSpeech) | 5 | **31.0** | 26.3 to 36.3 |

| Somebody says "marvin" (195 clips, 150 speakers) | Missed |
|---|---|
| Quiet room | 16.9% |
| 10 dB louder than the crying | 24.6% |
| As loud as the crying | 59.0% |

| Shipped networks, 23,180 parameters or fewer | Measured | Goal |
|---|---|---|
| 12-class accuracy on the published test set | 94.23% | at least 88.2% |
| int8 accuracy | 94.29% | within 1 point of fp32 |
| int8, sound to answer, p95, 1 thread | 3.6 ms | under 10 ms |
| Web request for a 1 s clip, p95 | 5.5 ms | under 100 ms |

A false wake writes a log line only if a command is heard within 3 seconds. That left 8 wrong lines in 5 hours of reading, 1.6 per hour, and 1 in the crying hour.

**No teacher, infant room or real child was recorded.** "Feeding", "nap" and "diaper" are not in the dataset, so go, down, up and yes stand in for them. The crying hour is 3.7 minutes of different sound, remixed. `REPORT.md` has every table and its limits.

## Run it

From this folder:

```
./vl -m p07_wakeword demo                     # needs trained models, see below
./vl -m p07_wakeword cache                    # once: compute the training pictures
./vl -m p07_wakeword ablation-train           # the four 12-class networks
./vl -m p07_wakeword train --task wake --augment shift-noise --init commands_shift-noise --epochs 5 --lr 2e-3
./vl -m p07_wakeword all                      # every table in REPORT.md
./vl -m pytest p07_wakeword -q
```

Trained models are not in the repo. Training took about 69 minutes of shared CPU time per DS-CNN here. Without the models, the tests that need them are skipped and the rest run. `./vl -m p07_wakeword --help` lists the commands. Each command's `--help` lists its flags.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use Python 3.12 with numpy, scipy, matplotlib, torch (CPU), onnx, onnxruntime, fastapi, uvicorn, httpx, threadpoolctl, sounddevice and pytest. Put P1's package `p01_phoneline` (the toneline repo) and P2's package `p02_features` (the burnprint repo) on the path.

## Your voice

```
./vl -m p07_wakeword selftest                           # ten attempts at the microphone
./vl -m p07_wakeword listen                             # live, writes data/p07_wakeword/cradlelog.txt
./vl -m p07_wakeword record --word bottle --count 30    # your own wake word
./vl -m p07_wakeword enroll --word bottle
```

Recordings stay in `data/`, which git ignores. The live test and the word "bottle" are **not measured** yet.

## The web service

`./vl -m p07_wakeword serve` listens on 127.0.0.1:8007. `POST /classify` takes a WAV of up to one second as the body. `GET /healthz` says it is up. The Docker lines are at the top of `Dockerfile`. The image takes 411 MB on disk (100 MB compressed) and holds no PyTorch.

## Data

Speech Commands v0.02, ESC-50 and LibriSpeech dev-clean, all in `data/`. ESC-50 is for non-commercial use only. The demo mixes a few seconds of its crying on your computer and prints the credit. `--no-noise-audio` keeps it silent.

## Read more

- `REPORT.md`: every result, with limits.
- `PLAN.md`: the plan as approved before the build.
- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p07.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

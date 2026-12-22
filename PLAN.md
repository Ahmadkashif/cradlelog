# Plan: P7 Wake Word on a CPU (Cradlelog)

Status: waiting for approval. No build code is written and nothing is installed or downloaded.
"Checked" means read or run on 22 Dec 2026. "Estimate" means not measured. "Probe" means timed with a throwaway script and an untrained network, on a busy machine (load average about 14).

## a. Scope

**From the spec**

1. Log-mel features from P2, padded or cropped to 1 s, normalized with statistics from training clips only.
2. A baseline CNN and a DS-CNN (depthwise separable) for the 12-class Speech Commands task.
3. An augmentation ablation: none, then shift and noise, then SpecAugment as well.
4. An evaluation report: top-1, per-class precision, recall and F1, confusion matrix, 10 error cases.
5. A wake-word detector, "marvin" against everything else: DET curve, false accepts per hour, and a threshold with a reason.
6. `model.onnx` and `model.int8.onnx`, with a parity test.
7. A latency table: PyTorch, ONNX fp32 and ONNX int8, with 1 and 8 threads, p50 and p95.
8. A FastAPI service (`POST /classify`, `GET /healthz`) and a Dockerfile.
9. `listen.py`: a live microphone detector with smoothing and a refractory period.

**Customer add-on from the brief**

- The false-accept test adds nursery noise: ESC-50 crying baby and laughing.
- A detection followed by a command appends a timestamped line, for example `feed logged 10:42`.

**Two small models, not one.** In the 12-class task, "marvin" belongs to the "unknown" class, so that model cannot be the wake word. The wake model says "marvin" or "not marvin". After a wake, the 12-class model listens for a command for 3 s.

| Spoken | Log line |
|---|---|
| marvin, go | feed logged |
| marvin, down | nap started |
| marvin, up | nap ended |
| marvin, yes | diaper logged |

These are stand-ins, because "feeding", "diaper" and "nap" are not in Speech Commands. `--map` changes them, and the deck says so.

**Stretch:** the custom word "bottle". The build ships the recording and fine-tuning tools. The result is "not measured" until the owner records. No text-to-speech package is installed, so the TTS half is left out.

**Not in scope:** the other stretch goals (AST, ESC-50 classification, distillation, Raspberry Pi, quantization-aware training).

### How false accepts are measured

Everything below is fixed before any result is seen.

| Stream | Made from | Length | Question |
|---|---|---|---|
| **Nursery (headline)** | ESC-50 crying and laughing, random gain, random overlaps | 1 h | Does a crying baby set it off? |
| Nursery with words | the same noise under test-set words that are not "marvin", 0 to 20 dB SNR | 1 h | Does talk over crying set it off? |
| Household noise with words | Speech Commands background files plus the same kind of words | 1 h | The spec's own test |
| Adult talk | LibriSpeech dev-clean, no line contains "marvin" (checked) | 5 h | Does normal talk set it off? |

- **Development and test never share sound.** The threshold is chosen on validation words, ESC-50 folds 1 and 2, and the first 80% of each background file. The test uses test words, folds 3 to 5 and the last 20%.
- **Threshold rule:** the lowest threshold with at most 1 false accept per hour on the development nursery streams. If none qualifies, the report says so.
- **Miss rate:** the 195 test "marvin" clips are placed into streams, clean and over nursery noise at 20, 10 and 0 dB. A hit is a trigger within 1 s of the word's end.
- **The hour is not an hour of different crying.** ESC-50 has 40 clips of 5 s for each class, so folds 3 to 5 hold only 4 minutes of unique sound. The hour remixes it. The report gives the unique minutes beside every rate.
- **Zero is not zero.** No false accept in 1 h only shows a rate below about 3 per hour with 95% confidence, if triggers are independent. Every rate gets a Poisson interval.
- The spec's 12-class result uses the official test set of 4,890 clips (checked). Its silence clips are cut from the same background files used for training noise, so the silence score is slightly flattered.

## b. Files and modules

```
p07_wakeword/
  __init__.py      constants: rate, window, hop, bands, labels
  __main__.py      argparse CLI
  frontend.py      the only feature path, for training, serving and the microphone
  data.py          file lists, official split, unknown and silence sampling
  augment.py       time shift, noise at random SNR, SpecAugment
  cache.py         cached log-mel copies and training statistics
  models.py        BaselineCNN, DSCNN, parameter and multiply counts, receptive field
  train.py         training loop, time budget, best checkpoint on validation
  evaluate.py      top-1, per-class table, confusion matrix, worst errors
  streams.py       builds the four streams from a seed
  detector.py      ring buffer, sliding window, smoothing, threshold, refractory period
  wake_eval.py     DET curve, false accepts per hour, miss rate, threshold rule
  export.py        ONNX export, static int8, parity
  latency.py       p50 and p95 with warm-up, by engine and thread count
  service.py       FastAPI app
  logbook.py       command to log line
  listen.py        live microphone, or a WAV played as if live
  enroll.py        record and fine-tune a custom word
  faults.py        every --inject fault
  plots.py, console.py, demo.py, run_*.py, deck_data.py
  tests/, outputs/, samples/
Dockerfile
REPORT.md
```

`frontend.py` calls `p02_features.logmel.log_mel` from the checkout in `../p02-burnprint`. P2 is not edited.

## c. CLI

`./vl -m p07_wakeword <subcommand>`

| Subcommand | Flags |
|---|---|
| `demo` | `--input WAV --map WORD=TEXT --threshold --stream-minutes 60 --no-play --no-pause` |
| `cache` | `--task commands,wake --copies 4 --seed` |
| `train` | `--task commands,wake --model cnn,dscnn --width 64 --augment none,shift-noise,all --epochs --minutes 18 --lr --balance none,weighted,sampler --init CHECKPOINT --seed` |
| `eval` | `--model --per-class --inject` |
| `errors` | `--count 10 --play` |
| `wake` | `--stream nursery,nursery-words,household,talk --minutes --stride-ms 100 --smooth 3 --refractory-ms 1000 --threshold --inject` |
| `export` | `--per-channel --reduce-range --calibration 256 --method static,dynamic` |
| `latency` | `--engine torch,onnx,int8 --threads 1 8 --runs 1000 --warmup 50 --with-features` |
| `serve` | `--host 127.0.0.1 --port 8007 --int8` |
| `roundtrip` | `--runs 200` (starts and stops its own local server) |
| `listen` | `--input WAV --device --threshold --smooth --refractory-ms --minutes` |
| `record`, `enroll` | `--word --count --seconds` |
| `selftest` | `--attempts 10` (the owner's live 8 out of 10 test) |
| `all` | `--only PREFIX` (saves stdout to `outputs/`) |

**Faults (`--inject`)**

| Fault | What it shows |
|---|---|
| `skew-scale` | serving uses HTK mel bands, training used Slaney |
| `skew-norm` | serving forgets the training mean and spread |
| `wrong-rate` | 48 kHz microphone audio read as 16 kHz |
| `no-refractory` | one word logs several feeds |
| `no-smoothing` | single-window spikes become false accepts |
| `bad-calibration` | int8 ranges set from silence only |

## d. Data and downloads

| Set, already in `./data` (checked) | Used for | Licence |
|---|---|---|
| Speech Commands v0.02: 84,843 train, 9,981 validation, 11,005 test clips. No speaker is in two splits | training, thresholds, streams | CC BY 4.0 |
| "marvin" in it: 1,710 train, 195 validation, 195 test | wake model | CC BY 4.0 |
| Official 12-class test set: 4,890 clips | headline accuracy | CC BY 4.0 |
| LibriSpeech dev-clean, about 5 h | adult talk stream | CC BY 4.0 |
| ESC-50: 40 crying and 40 laughing clips of 5 s | nursery noise, local only | CC BY-NC |

- **No new dataset.** The Docker image would pull `python:3.12-slim` and a few wheels (question 2).
- The feature cache is about 0.8 GB for the 12-class task and similar for the wake task (estimate: 150 MB per copy). It lives in `data/p07_wakeword/`, with the models.
- **ESC-50 is never used for training**, never committed and never in the deck. The deck shows score timelines and counts from it, not its audio or its spectrograms.
- **Committed audio:** at most 6 Speech Commands clips of 1 s, credited in `NOTICE.md`. Models are not committed.

## e. Packages to install

None. Checked in the shared environment: torch 2.15.0+cpu, onnx 1.23.2, onnxruntime 1.31.1, fastapi 0.168.4, uvicorn 0.58.0, pydantic 2.14.4, sounddevice 0.5.6, numpy 2.5.4, scipy 1.18.1. FastAPI's test client imports.

- `torch.onnx.export` needs `onnxscript` for its new exporter, and that is missing. The older exporter (`dynamo=False`) works here (probe), so the build uses it.
- `POST /classify` takes the WAV as the raw request body, so `python-multipart` is not needed.

## f. Tests

| Acceptance criterion | Test | Could be xfail? |
|---|---|---|
| 12-class top-1 at least 88.2% on the official test set | `test_accuracy.py` | Unlikely |
| Target 93 to 95% with DS-CNN and augmentation | `test_accuracy.py` | Yes. The published 95.4% used far more training |
| int8 within 1 point of fp32 | `test_export.py` | Possibly. If so, per-channel ranges and calibration are checked first |
| Per-window p95 under 10 ms, 1 thread, features included | `test_latency.py`, marked `slow` | Unlikely |
| Round trip for a 1 s clip under 100 ms | `test_service.py`, marked `slow` | Unlikely |
| Live: 8 of 10 detected, at most 1 false trigger in 10 min of talk | none: needs the owner. `selftest` measures it | Reported as "not measured" |

Added tests:

- `test_frontend.py`: training, service and streaming paths give identical features for the same samples. This is the train/serve skew test.
- `test_data.py`: no speaker crosses splits; statistics use training clips only.
- `test_models.py`: shapes, parameter count, receptive field, and overfitting one small batch.
- `test_detector.py`: ring buffer against plain slicing, one trigger per word, refractory period.
- `test_streams.py`: development and test share no source file; the same seed gives the same stream.
- `test_wake_eval.py`: hits, misses and false accepts counted by hand on a tiny example.
- `test_service.py`: bad WAV, wrong rate, stereo and over-long input give clear errors.
- `test_cli.py`: every subcommand parses and every fault changes the output.

False accepts per hour and miss rate have no pass mark. They are reported as they come out.

## g. The demo, minute by minute

`./vl -m p07_wakeword demo`, about 4 minutes with audio. It needs no microphone.

| Time | Step | See | Hear |
|---|---|---|---|
| 0:00 | 1. The teacher's problem | what will be said | |
| 0:20 | 2. "marvin, go" | score per window, trigger, `feed logged 10:42` | the two words |
| 1:00 | 3. Sound to features | shapes from samples to score | |
| 1:30 | 4. One word, one log line | the same clip without the refractory period | |
| 2:00 | 5. The same words over crying | the score timeline | |
| 2:30 | 6. An hour of nursery noise | a live count of false accepts, faster than real time | |
| 3:20 | 7. Where it fails | a missed "marvin" and the word most often mistaken for it | both clips |
| 3:50 | 8. The score | false accepts per hour, miss rate, int8 latency | |

The clips are test clips with the middle score of their group, not the best ones. `listen` is the live version for the owner's own voice.

## h. Deck outline

About 27 slides at `study-track/tours/p07.html`. (W) marks a live widget.

| Chapter | Slides |
|---|---|
| Start | 1 title and the number; 2 watch it run; 3 where P7 sits |
| The task | 4 twelve classes and "unknown"; 5 features from P2, one path for training and serving |
| CNN | 6 convolution on a spectrogram (W); 7 receptive field (W); 8 depthwise separable, parameters and multiplies (W); 9 BatchNorm in one picture |
| Training | 10 augmentation (W: shift, noise, masks); 11 ablation; 12 class imbalance; 13 confusion matrix; 14 listen to the errors |
| Wake word | 15 sliding window, smoothing, refractory period (W); 16 threshold on real scores (W); 17 DET curve; 18 the nursery hour; 19 what an hour can and cannot prove |
| Ship it | 20 ONNX parity; 21 int8 (W: rounding weights); 22 latency table; 23 service and skew |
| Own it | 24 break it; 25 code map and numbers; 26 defend it; 27 quiz and your day |

The result leads the title slide, good or bad. If the detector fires too often in crying noise, that is the headline.

## i. Compute

The DS-CNN has 64 channels, four separable blocks, a 40 x 51 input (40 bands, 25 ms window, 20 ms hop) and 23,180 parameters (probe).

| Measured with the probe, untrained network, 1 thread, busy machine | Time |
|---|---|
| Features for a 1 s window, float32 path | p50 0.28 ms, p95 0.45 ms |
| ONNX fp32, one window | p50 0.54 ms, p95 0.80 ms |
| ONNX int8, one window | p50 0.48 ms, p95 0.74 ms |
| Training, CPU time per clip | 8.5 ms |

- P2's default float64 path takes p50 2.1 ms, so training and serving both use `dtype="float32"`.
- This CPU has AVX2 but no VNNI (checked). int8 may be barely faster than fp32, and ranges are reduced to 7 bits to avoid saturation.

**Training plan (estimates).** An epoch is about 37,000 clips, or 313 CPU-seconds. On 8 cores that is 40 s at best and about 65 s in practice.

| Run | Epochs | Time | Expected result |
|---|---|---|---|
| Baseline CNN, full augmentation | 12 | 10 to 15 min | 88 to 92% top-1 |
| DS-CNN, no augmentation | 12 | 8 to 13 min | 90 to 93% |
| DS-CNN, shift and noise | 12 | 8 to 13 min | 91 to 94% |
| DS-CNN, shift, noise and SpecAugment | 12 | 8 to 13 min | 92 to 94.5% |
| Wake model, starting from the best DS-CNN | 8 | 6 to 9 min | no estimate |

- Every run stops at `--minutes 18` and keeps the best validation checkpoint. All four 12-class runs get the same number of epochs.
- A 2-epoch pilot sets the real epoch count before the ablation starts.
- Five training runs plus one latency run means six quiet-window claims, about 60 to 75 min of lock time in total. Each claim is released before the next.
- Other work: feature caches 1 to 3 min each, a 1 h stream under 1 min, the 5 h talk stream 3 min or less (split by hour), and tests about 1 min.

Published figures, cited and not reproduced here: 88.2% (Warden 2018) and 95.4% for DS-CNN (Hello Edge, 2017).

## j. Risks and open questions

**Risks**

1. **Crying may trigger the detector.** The model never trains on crying, because ESC-50 is kept for the test. A high rate is a real finding.
2. **Little unique nursery sound.** Four minutes cannot stand in for a real room. There is also no room echo, no distance and no real teacher.
3. **Twelve epochs may be too few** for the 93% target. The test is then marked xfail with the number reached.
4. **Clips joined into a stream are not natural speech.** Edges between clips can cause false accepts of their own, so joins are cross-faded.
5. **Listening to 10 errors needs ears.** The build picks and plays them, and lists label and prediction. The "what I heard" column stays empty for the owner.
6. **`./vl` sets 8 threads.** Single-thread timings limit threads inside the process (ONNX session options, `torch.set_num_threads`, `threadpoolctl`), and the output records it.

**Questions for the orchestrator**

1. Are six quiet-window claims (about 60 to 75 min in total) acceptable? The cheaper choice drops the baseline CNN to a 4-epoch run, which makes its comparison unfair. I recommend the full set.
2. May I build and run the Docker image locally, once? It downloads an estimated 200 to 400 MB, and it needs P1 and P2 as extra build contexts because they are separate repos. If not, I ship the Dockerfile marked "not built".
3. May the local demo play a few seconds of ESC-50 crying through the speakers? You limited it to background in the false-accept test. The plan assumes no, and shows a timeline instead.
4. Is the "marvin" plus stand-in command table in section a fine for the customer story?

## k. Build order

| Milestone | Done when |
|---|---|
| M1 Front end, data lists, caches | skew and split tests pass |
| M2 Models and trainer | overfits one batch; the pilot gives real epoch times |
| M3 Four 12-class runs | ablation table saved |
| M4 Evaluation | per-class table, confusion matrix and 10 errors saved |
| M5 Wake model, streams, detector | threshold fixed on development streams, then the test streams run once |
| M6 ONNX and int8 | parity and accuracy change saved |
| M7 Latency | table saved from a quiet window |
| M8 Service, Dockerfile, `listen`, `selftest`, `enroll` | round trip measured; a WAV runs through the live path |
| M9 Faults and demo | every fault shows its symptom; the demo runs end to end |
| M10 `REPORT.md`, README, `NOTICE.md`, deck | every number traced to `outputs/` |
| M11 Full tests, push, PR | finish report sent |

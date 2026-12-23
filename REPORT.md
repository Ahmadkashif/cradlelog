# Cradlelog: results

What was built, what was measured, and what the numbers do not show. Every figure comes from a run saved in `p07_wakeword/outputs/`. The build ran on 8 CPU cores of a machine shared with three other builds.

**In short**

- One false accept in an hour of crying and laughing. 155 in five hours of people reading aloud, which is 31 per hour. Teachers talk all day, so this detector is not ready for a real room.
- It misses 16.9% of "marvin"s in a quiet room and 24.6% when the word is 10 dB louder than the crying.
- The 12-class command model scores 94.23% on the published test set, above the 88.2% goal.
- int8 costs no accuracy. One window takes 3.6 ms at p95 on one thread, features included.
- Noise in training cost 0.8 points on clean clips and won 6.2 points over crying. SpecAugment hurt both.

## 1. Acceptance criteria

| Criterion | Result | Met? | Log |
|---|---|---|---|
| 12-class top-1 at least 88.2% | 94.23% (95% interval 93.5 to 94.9) | yes | `log_eval.txt` |
| Target 93 to 95% with DS-CNN and augmentation | 94.23% | yes | `log_eval.txt` |
| int8 within about 1 point of fp32 | 94.29% against 94.23% | yes | `log_export.txt` |
| One window, p95 under 10 ms, 1 thread | 3.6 ms (int8), 3.5 ms (fp32) | yes | `log_latency.txt` |
| Web request for a 1 s clip under 100 ms | 2.1 ms p50, 5.5 ms p95 | yes | `log_roundtrip.txt` |
| Live: 8 of 10 heard, at most 1 false trigger in 10 minutes of talk | **not measured**, it needs the owner's voice | open | `selftest` |

The brief's numbers, false accepts per hour and miss rate, had no pass mark. For the live goal, 31 per hour would be about 5 false triggers in 10 minutes of read speech, so expect that half to fail.

## 2. Four networks

10 epochs each, official 12-class test set, 4,890 clips. Logs: `log_choose.txt`, `log_ablation.txt`.

| Network and training | Validation % | Test % | Test over crying % |
|---|---|---|---|
| Baseline CNN, all augmentation | 83.97 | 82.58 | 47.01 |
| DS-CNN, none | 94.82 | **95.07** | 69.75 |
| **DS-CNN, shift + noise (shipped)** | 94.28 | 94.23 | **75.95** |
| DS-CNN, shift + noise + SpecAugment | 92.26 | 91.60 | 69.81 |

- "Over crying" plays ESC-50 crying or laughing 5 dB below each word. ESC-50 was never used for training.
- The shipped model has the best average of clean and crying accuracy on **validation** sound. The rule was fixed before the comparison ran, and the test columns were read afterwards.
- SpecAugment may catch up with more epochs. At 10 epochs its training loss was still 0.69, against 0.24 without it, so this small network was not overfitting.
- The baseline CNN misses the 88.2% mark. The goal applies to the best model.
- The four trained side by side with 2 threads each, over several sessions. The minutes in the log are wall time on a shared machine, not a clean timing.
- Published numbers, not reproduced here: 88.2% (Warden 2018) and 95.4% for a DS-CNN on v0.01 (Hello Edge 2017).
- The official silence clips are cut from the same background files as the training noise. That flatters the silence class a little, for everyone who reports on this set.

![Loss and validation accuracy at equal epochs](p07_wakeword/outputs/ablation_curves.png)
![Confusion matrix of the shipped command model](p07_wakeword/outputs/confusion_commands_shift-noise.png)

"Unknown" is the weakest class, at 85.8% F1. The most common mix-ups are off heard as up (14), go as down (14) and no as go (13). The ten surest mistakes are in `log_errors.txt`. Nobody has listened to them yet, so the column for what is heard is open.

## 3. The wake word

The wake model starts from the command model's weights and trained for 5 epochs, 15.5 minutes on 8 threads. The plan said 8 epochs. It was cut to fit one reserved quiet window. The best epoch was the third.

**Rule, fixed before any test run:** the lowest threshold with at most 1 false accept per hour on 2 hours of development sound. It gave 0.9975 (`log_threshold.txt`).

| Test sound, nobody says "marvin" | Hours | Different sound | False accepts | Per hour | 95% interval |
|---|---|---|---|---|---|
| Crying and laughing | 1 | 3.7 min | 1 | **1.0** | 0.03 to 5.57 |
| The same, with other words | 1 | 3.7 min | 0 | 0 | 0 to 3.69 |
| Dataset background noise and other words | 1 | 1.3 min of noise | 1 | 1.0 | 0.03 to 5.57 |
| **People reading aloud** | 5 | 300 min | 155 | **31.0** | 26.3 to 36.3 |

| "Marvin", 195 clips, 150 speakers | Missed % | Median time to trigger |
|---|---|---|
| Quiet room | 16.9 | 0.84 s |
| 20 dB over crying | 17.9 | 0.85 s |
| 10 dB over crying | 24.6 | 0.87 s |
| 0 dB, as loud as the crying | 59.0 | 0.87 s |

**What reaches the log.** A false wake writes a line only if the command model then hears one of the four mapped commands within 3 seconds (`log_logs.txt`).

| Sound | Hours | False wakes | Wrong log lines | Per hour | 95% interval |
|---|---|---|---|---|---|
| Crying and laughing | 1 | 1 | 1 | 1.0 | 0.03 to 5.57 |
| People reading aloud | 5 | 155 | 8 | 1.6 | 0.69 to 3.15 |

**Why talk is so much worse.** The training negatives are single words with silence around them, and the development sound has no running speech either. So neither the network nor the threshold rule ever saw it. That is the likely cause. It was not tested by retraining.

**No threshold fixes it.** At 0.9999 talk falls to 3 per hour, and 50.3% of the words are missed at 10 dB (`log_det.txt`).

![Missed words against false accepts, and false accepts against the threshold](p07_wakeword/outputs/wake_det.png)

**A bug in the test, found and fixed.** The first miss test raised each word over the crying until it clipped: 83% of the words at 20 dB. It showed 39% missed at 20 dB and 22% at 10 dB, which cannot be right. Now the word keeps one level and the crying is scaled. The fix also changed the loudest words in the development sound, so the same rule was run again and the threshold moved from 0.9910 to 0.9975. The test sound had been scored once by then. The rule did not change. A test now checks for clipping.

## 4. Shipping it

| Command model | File | Largest output gap to PyTorch | Test top-1 |
|---|---|---|---|
| PyTorch | 113 kB | 0 | 94.23% |
| ONNX fp32 | 95 kB | 0.000019 | 94.23% |
| ONNX int8, static (shipped) | 51 kB | 7.3 | 94.29% |
| ONNX int8, dynamic | 46 kB | 2.5 | 94.03% |

The gaps are in raw outputs. The command model's fp32 and int8 files pick the same class on 99.04% of test clips.

**int8 as a wake word** (`log_wake_int8.txt`, `log_miss_int8.txt`). All results in section 3 use fp32. With int8 and the same threshold: 1 false accept in the crying hour, 27.2 per hour in talk, 17.9% missed in quiet and 25.6% missed at 10 dB. That is slightly stricter, and the same picture.

| Wake model, batch 1 | Threads | Network only, p50 / p95 ms | Sound to answer, p50 / p95 ms |
|---|---|---|---|
| PyTorch | 1 | 1.04 / 4.50 | 2.06 / 5.94 |
| PyTorch | 8 | 1.93 / 10.34 | 2.39 / 48.52 |
| ONNX fp32 | 1 | 0.22 / 3.24 | 0.50 / 3.51 |
| ONNX fp32 | 8 | 0.12 / 3.20 | 0.50 / 6.64 |
| ONNX int8 | 1 | 0.26 / 3.29 | 0.53 / 3.60 |
| ONNX int8 | 8 | 0.27 / 3.98 | 0.56 / 6.66 |

1,000 timed runs after 50 warm-up runs. Other jobs kept all 8 cores 100% busy before and after the run, so the p95 values are worse than an idle machine would give. int8 is no faster than fp32 here: this CPU has AVX2 but no VNNI, so weights use 7 bits. Eight threads do not help from sound to answer, and make p95 worse, because the network is so small. Logs: `log_latency.txt`, `log_roundtrip.txt`.

The Docker image `cradlelog:local` takes 411 MB on disk, 100 MB compressed, and holds no PyTorch (`log_docker.txt`). **The first image was broken:** `/healthz` said ok and every `/classify` returned 422, because FastAPI could not find a type that was imported inside a function. The tests for that route had been skipped, since no trained model existed when they were written. One test now posts a clip to a stub model and always runs.

## 5. Broken on purpose

| Fault | Effect |
|---|---|
| Service forgets to normalize | 94.23% falls to 14.97%. In the crying hour it shows 0 false accepts, because it hears nothing |
| Mel triangles from another library | 94.23% falls to 90.27%. Missed at 10 dB rises from 24.6% to 39.0% |
| 48 kHz audio read as 16 kHz | 94.23% falls to 12.80% |
| Threshold 0.5 | 320 false accepts per hour in crying, 553 in talk |
| No refractory period | 706 extra triggers on 195 words |
| No smoothing | crying with other words goes from 0 to 4 per hour, crying alone stays at 1 |
| int8 ranges from background noise only | expected damage, found none: 94.25% |

## 6. A new wake word from 30 clips

With "sheila" and 30 dataset clips, 37.3% of held-back clips were detected, and 1.05% of other words set it off (`log_enroll.txt`). The base model had already learned "sheila" as a word to ignore, so a truly new word may do better or worse. "Bottle" is **not measured**: it needs the owner's recordings.

## 7. What this does not show

- Nothing about a real infant room, a real teacher or a real microphone on a wall. There is no room echo in the test.
- The crying hour repeats 48 clips. If one clip fools the detector it can do so again, so the interval is too narrow.
- Zero false accepts in one hour still allows 3.7 per hour. Showing "under one a day" needs about 89 hours without one.
- Reading aloud is not the same as adults talking to babies. It is the closest speech in the shared data.
- The command words are stand-ins.
- The next step is negatives cut from running speech, in training and in the development sound, and then a new threshold.

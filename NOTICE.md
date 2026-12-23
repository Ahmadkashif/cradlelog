# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). The files below come from other people's datasets and **are not covered by the MIT licence**. They keep their original licence.

## Audio clips in `p07_wakeword/samples/`

All clips come from **Speech Commands v0.02**, Pete Warden, Google, 2018. https://arxiv.org/abs/1804.03209. Licence: **CC BY 4.0**. They are byte-for-byte copies with new file names. `p07_wakeword/samples/SOURCES.txt` gives the original name of each clip. The study-track deck carries the same clips in `study-track/assets/p07/audio/`, under the same licence.

## Plots and numbers made from datasets

| Files in `p07_wakeword/outputs/` | Made from | Licence of the source |
|---|---|---|
| `confusion_*`, `ablation_curves.png`, `history_*`, the pictures and weights in `deck_data.js` | Speech Commands v0.02 (above) | CC BY 4.0 |
| `wake_*`, `miss_*`, `demo_timeline.png`, `det.json`, `wake_det.png`, `threshold.json` | Counts and scores of our detector on Speech Commands, ESC-50 and LibriSpeech. No sound or picture of a clip. | CC BY 4.0 (Speech Commands, LibriSpeech), CC BY-NC 3.0 (ESC-50) |

LibriSpeech dev-clean: Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur. https://www.openslr.org/12

ESC-50: Karol J. Piczak, "ESC: Dataset for Environmental Sound Classification", 2015. https://github.com/karolpiczak/ESC-50. Its licence does not allow commercial use, so no ESC-50 audio, and no picture of an ESC-50 clip, is in this repo or in the deck. The demo mixes a few seconds of it on your own computer, prints this credit, and keeps the file out of git. `--no-noise-audio` turns the playback off.

The trained models are not in this repo.

Licences: https://creativecommons.org/licenses/by/4.0/ and https://creativecommons.org/licenses/by-nc/3.0/

The full datasets are downloaded into `./data` and are never committed.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.

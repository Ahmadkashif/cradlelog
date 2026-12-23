# Cradlelog web service: POST a one-second WAV to /classify.
# Two packages come from sibling repos (toneline and burnprint) and the trained
# models from ./data, so the build needs three extra contexts. From this folder:
#
#   docker build -t cradlelog:local \
#     --build-context toneline=../p01-toneline \
#     --build-context burnprint=../p02-burnprint \
#     --build-context models=../../voicelab/data/p07_wakeword/models .
#   docker run --rm --cpuset-cpus 0-7 -p 127.0.0.1:8007:8007 cradlelog:local
FROM python:3.12-slim

RUN pip install --no-cache-dir numpy==2.5.4 onnxruntime==1.31.1 fastapi==0.168.4 uvicorn==0.58.0 pydantic==2.14.4

WORKDIR /app
COPY --from=toneline p01_phoneline/*.py p01_phoneline/
COPY --from=burnprint p02_features/*.py p02_features/
COPY p07_wakeword/*.py p07_wakeword/
COPY --from=models commands_shift-noise/meta.json commands_shift-noise/model.onnx commands_shift-noise/model.int8.onnx data/p07_wakeword/models/commands_shift-noise/
COPY --from=models wake/meta.json wake/model.onnx wake/model.int8.onnx data/p07_wakeword/models/wake/

RUN useradd --no-create-home app && mkdir -p p07_wakeword/outputs && chown app p07_wakeword/outputs
USER app
EXPOSE 8007
# 0.0.0.0 is inside the container only; the docker run line publishes it on 127.0.0.1
CMD ["python", "-m", "p07_wakeword", "serve", "--host", "0.0.0.0", "--int8"]

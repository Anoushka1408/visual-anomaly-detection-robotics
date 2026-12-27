# Not locally validated: Docker is unavailable on the development machine.
# CI verifies mock startup and offline real-model parity using a synthetic fixture.
#
# Build:  docker build -t hazard-api .
# Run:    docker run -p 8000:8000 -v <folder containing model.ckpt>:/model hazard-api
# Then open http://127.0.0.1:8000
#
# The complete fitted checkpoint is not part of the image. Mount its folder with
# the file named model.ckpt. Inference restores all weights without downloading them.
FROM python:3.12-slim

WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "anomalib==2.6.2" fastapi==0.162.0 "uvicorn[standard]==0.54.0" python-multipart==0.0.33 \
    pillow==12.3.0 opencv-python-headless==5.0.0.93 numpy==2.5.3 timm==1.0.30 safetensors

COPY app ./app
COPY experiments ./experiments
ENV PATCHCORE_CKPT=/model/model.ckpt
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

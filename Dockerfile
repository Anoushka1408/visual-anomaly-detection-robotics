# Not locally validated: Docker is unavailable on the development machine.
# CI builds this image and smoke-tests mock API startup; real-model container parity remains separate.
#
# Build:  docker build -t hazard-api .
# Run:    docker run -p 8000:8000 -v <folder containing model.ckpt>:/model hazard-api
# Then open http://127.0.0.1:8000
#
# The model checkpoint is not part of the image (137 MB). Mount the folder that holds it,
# named model.ckpt. The first start also downloads the WideResNet-50 weights, so it needs internet.
FROM python:3.12-slim

WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "anomalib==2.6.2" fastapi==0.162.0 "uvicorn[standard]==0.54.0" python-multipart==0.0.33 \
    pillow==12.3.0 opencv-python-headless==5.0.0.93 numpy==2.5.3

COPY app ./app
ENV PATCHCORE_CKPT=/model/model.ckpt
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

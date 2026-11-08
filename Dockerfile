# UNTESTED: written without access to Docker. Build and report any error before relying on it.
#
# Build:  docker build -t hazard-api .
# Run:    docker run -p 8000:8000 -v <folder containing model.ckpt>:/model hazard-api
# Then open http://127.0.0.1:8000
#
# The model checkpoint is not part of the image (137 MB). Mount the folder that holds it,
# named model.ckpt. The first start also downloads the WideResNet-50 weights, so it needs internet.
FROM python:3.11-slim

WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "anomalib[core]" fastapi "uvicorn[standard]" python-multipart \
    pillow opencv-python-headless numpy

COPY app ./app
ENV PATCHCORE_CKPT=/model/model.ckpt
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

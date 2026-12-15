# Reproducible lightweight QA / CI test-runner image (pytest + CPU PyTorch).
# Note: For full 4K video ALPR/VMMR inference (YOLO, FastPlateOCR, SigLIP),
# install full requirements.txt on a CUDA host (see setup.bat / README.md).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System libs required by OpenCV headless and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Lightweight test & evaluation baseline (CPU PyTorch + core QA deps)
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install "pytest>=8.0.0" "openpyxl>=3.1.2" numpy "opencv-python-headless>=4.9.0" "pillow>=10.0.0"

COPY . .

CMD ["python", "-m", "pytest", "-v"]

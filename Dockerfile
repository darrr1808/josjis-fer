# Hugging Face Spaces (Docker, CPU) / any container host.
# requirements.txt carries PEP 508 markers: on Linux this installs CPU-only torch
# (torch==2.4.1+cpu from the PyTorch CPU index) and opencv-python-headless.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Runtime libs for OpenCV headless + MediaPipe (libGL/glib/sm/xext/xrender) and
# torch's OpenMP runtime (libgomp1).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so code edits do not invalidate the pip layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# HF Spaces expects the app on port 7860 (works for plain `docker run -p 7860:7860` too).
EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port", "7860", "--server.address", "0.0.0.0", "--server.headless", "true"]

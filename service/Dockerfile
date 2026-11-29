# EDUCATION ONLY - NOT FOR CLINICAL USE. Build context: repo root.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XRV_WEIGHTS_DIR=/app/models/xrv

# opencv-python (pulled in by grad-cam) needs libGL / glib at import time
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY service/requirements.txt service/requirements.txt
RUN pip install -r service/requirements.txt

COPY service/ service/

EXPOSE 8000
# Access log disabled: image URLs may carry ?token=
CMD ["uvicorn", "service.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

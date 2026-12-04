# Dockerfile for Address Transliteration Microservice
# Active model: AI4Bharat IndicXlit (PyTorch/fairseq), downloaded on first boot
# into ~/.AI4Bharat_Xlit_Models (mount a volume there to persist across rebuilds).
# Python 3.10 is required: fairseq (IndicXlit dependency) does not build on
# Python 3.12+ with modern pip (old omegaconf metadata + fairseq/version.txt).
FROM python:3.10-slim

# fairseq / Cython extensions need a compiler during pip install
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential gcc g++ make git \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    USE_DICTIONARY=false \
    XLIT_RESCORE=true \
    XLIT_BEAM_WIDTH=4 \
    NATIVIZE_NUMERALS=true

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source code and dictionaries (dictionaries are optional now)
COPY transliterator.py address_terms.json address_terms_hi.json api.py ./
# Legacy ONNX assets - only used when backend='onnx' is explicitly requested
COPY onnx_models/ ./onnx_models/

EXPOSE 8000

# First boot downloads ~274 MB of model + rescore dictionaries, so allow a
# generous start period before the healthcheck becomes fatal.
HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["python", "api.py"]

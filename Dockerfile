# Ultra-lightweight Dockerfile for Address Transliteration Microservice
# Total image size: ~230 MB | Runtime RAM: ~90-120 MB
FROM python:3.12-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

WORKDIR /app

# Install only the 5 minimal dependencies (numpy, onnxruntime, etc.)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, dictionaries, and ONNX models
COPY transliterator.py address_terms.json address_terms_hi.json api.py ./
COPY onnx_models/ ./onnx_models/

# Expose port
EXPOSE 8000

# Container healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start the API service
CMD ["python", "api.py"]

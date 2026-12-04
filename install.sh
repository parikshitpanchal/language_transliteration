#!/usr/bin/env bash
# CPU-only install for IndicXlit on Python 3.10.
# Avoids the ~2.5 GB CUDA download that fills disk quota.
set -euo pipefail

cd "$(dirname "$0")"
source .venv310/bin/activate

echo "Step 1/5  CPU-only PyTorch (no CUDA libraries) ..."
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.2.2"

echo "Step 2/5  numpy 1.x + Cython + fairseq build-time deps ..."
python -m pip install --no-cache-dir "numpy==1.26.4" "cython<3" \
  "setuptools<70" "omegaconf==2.0.6" "hydra-core==1.0.7" \
  antlr4-python3-runtime==4.8 sacrebleu regex bitarray

echo "Step 3/5  AI4Bharat wrapper WITHOUT its dependencies ..."
python -m pip install --no-cache-dir --no-deps ai4bharat-transliteration==1.1.3

echo "Step 4/5  fairseq from source WITHOUT pulling a new torch ..."
# The fairseq sdist ships .pyx files but NOT the generated .cpp files, so we
# clone it, run Cython to generate them, then install against the CPU torch.
rm -rf /tmp/fairseq-build
git clone --depth 1 --branch v0.12.2 https://github.com/facebookresearch/fairseq.git /tmp/fairseq-build
cd /tmp/fairseq-build
# Generate the C++ sources that setup.py expects to find.
cython --cplus -3 fairseq/data/data_utils_fast.pyx -o fairseq/data/data_utils_fast.cpp
cython --cplus -3 fairseq/data/token_block_utils_fast.pyx -o fairseq/data/token_block_utils_fast.cpp
# Point setup.py at the generated .cpp files instead of .pyx so the build
# does not need to cythonize again (which caused the missing-.cpp error).
sed -i 's|sources=\["fairseq/data/data_utils_fast.pyx"\]|sources=["fairseq/data/data_utils_fast.cpp"]|' setup.py
sed -i 's|sources=\["fairseq/data/token_block_utils_fast.pyx"\]|sources=["fairseq/data/token_block_utils_fast.cpp"]|' setup.py
python -m pip install --no-cache-dir --no-deps --no-build-isolation .
cd - > /dev/null

echo "Step 5/5  remaining light dependencies (no torch, no fairseq) ..."
python -m pip install --no-cache-dir \
  pydload flask flask-cors gevent sacremoses pandas tqdm ujson mock \
  tensorboardX pyarrow "urduhack==0.1.4" indic-nlp-library

echo "Done. Verify with: python -c 'import torch, fairseq, ai4bharat.transliteration; print(torch.__version__, fairseq.__version__)'"

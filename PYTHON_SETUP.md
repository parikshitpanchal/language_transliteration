# Python setup for local testing (no Docker)

The official IndicXlit model uses **fairseq**, an old library that does not
install cleanly on Python 3.12/3.14 with modern pip. Install a separate older
Python and use it only for this project. Your current Python is untouched.

**Recommended: Python 3.10.** fairseq 0.12.2 has prebuilt wheels only up to
Python 3.8, but it *can* build from source on 3.10 with the pip workaround below.
Python 3.8 would give a prebuilt wheel but an older PyTorch; 3.10 is the best
balance.

---

## Step 1 — Install Python 3.10 (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y software-properties-common git build-essential
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev
python3.10 --version
```

## Step 2 — Create a fresh venv with 3.10

```bash
cd "/run/media/parik/OS/My Project/language_transliteration"
python3.10 -m venv .venv310
source .venv310/bin/activate
python -V                                  # Python 3.10.x
python -m pip install --upgrade "pip<24.1" setuptools wheel
```

`pip<24.1` is required because newer pip rejects `omegaconf==2.0.5` metadata
(`PyYAML (>=5.1.*)`), which fairseq depends on.

## Step 3 — Install the dependencies (one command)

PyPI's `torch` wheel pulls ~2.5 GB of CUDA libraries (that is what caused your
`Disk quota exceeded` error). The project includes a script that installs a
CPU-only torch first and then everything else with `--no-deps`, so CUDA is
never downloaded:

```bash
bash install.sh
```

It performs, in order:
1. `pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.2.2"` (~200 MB, CPU only)
2. `numpy==1.26.4`
3. `ai4bharat-transliteration==1.1.3` with `--no-deps`
4. fairseq v0.12.2 from source with `--no-deps --no-build-isolation`
5. the remaining light dependencies (`urduhack==0.1.4` is pinned to avoid TensorFlow)

All commands use `--no-cache-dir` so your pip cache does not fill up.

If a step fails, run the commands in `install.sh` manually to see exactly
where. After it finishes, verify:

```bash
python -c "import torch, fairseq, ai4bharat.transliteration; print(torch.__version__, fairseq.__version__)"
```

## Step 4 — Verify

```bash
python -c "import torch, fairseq, ai4bharat.transliteration; print(torch.__version__, fairseq.__version__)"
python test_api.py                 # 31 smoke checks; no model download
python compare_modes.py --limit 5 --show 5   # first run downloads ~274 MB model
python api.py                      # serves http://localhost:8000
```

The model downloads once into `~/.AI4Bharat_Xlit_Models`. To speed it up,
pre-download and unzip manually:

```bash
mkdir -p ~/.AI4Bharat_Xlit_Models/en2indic/v1.0
wget https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip -O /tmp/xlit.zip
unzip /tmp/xlit.zip -d ~/.AI4Bharat_Xlit_Models/en2indic/v1.0/
# also needed for rescore=True:
wget https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/word_prob_dicts.zip -O /tmp/dicts.zip
unzip /tmp/dicts.zip -d ~/.AI4Bharat_Xlit_Models/en2indic/v1.0/
```

## Step 5 — VS Code

1. Open the project folder.
2. `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv310/bin/python`.
   If it doesn't show up, choose **Enter interpreter path** and paste:
   `/run/media/parik/OS/My Project/language_transliteration/.venv310/bin/python`
3. New VS Code terminal auto-activates it; run `python api.py`.
4. Optional `.vscode/settings.json`:
   ```json
   {
     "python.defaultInterpreterPath": "${workspaceFolder}/.venv310/bin/python",
     "python.terminal.activateEnvironment": true
   }
   ```

## Troubleshooting

| Error | Fix |
| :--- | :--- |
| `flatbuffers==25.12.1` not found | Fixed — removed from `requirements.txt` (unused). |
| `Disk quota exceeded` / huge CUDA download | Run `bash install.sh` (Step 3); it uses a CPU-only torch with `--no-deps`. |
| `omegaconf ... .* suffix ...` | Use `pip<24.1` (Step 2). |
| `fairseq/data/data_utils_fast.cpp: No such file` | Fixed — `install.sh` clones fairseq and runs Cython to generate the `.cpp` files before building. |
| `fairseq/version.txt` not found | Fixed — `install.sh` builds from the git clone, not the broken sdist. |
| numpy binary incompatibility | Keep numpy 1.26.4; reinstall with `pip install --upgrade numpy` if needed. |
| `No module named ai4bharat` | Make sure `.venv310` is activated (`which python`). |

## Note on the old `venv` folder

Your existing `venv/` is Python 3.14 and cannot be used for this project.
Leave it as-is for other work and use `.venv310/` for this project only.

"""
Address Transliterator / Translator: English -> Gujarati / Hindi

Supports multiple switchable local backends via MODEL_BACKEND (or per-request
`model` / `backend` in the API):
- `indictrans2` (default): AI4Bharat IndicTrans2 (`ai4bharat/indictrans2-en-indic-dist-200M`)
  for full English -> Gujarati/Hindi translation (e.g. "Near C.G. Road" -> "સી.જી. રોડ નજીક").
- `indicxlit` (alias `pytorch`): AI4Bharat IndicXlit (`ai4bharat/indicxlit-en-indic-v1.0`)
  for phonetic word-by-word transliteration.
- `onnx`: Legacy INT8 ONNX greedy transliteration engine.

Dictionary/rule pipeline can be toggled with USE_DICTIONARY=true/false.
"""

import json
import os
import re
import sys
from pathlib import Path


# --------------------------------------------------------------------------- #
# Configuration (loads .env if present; shell/Docker env vars take precedence)
# --------------------------------------------------------------------------- #

def _load_dotenv():
    env_path = Path(__file__).parent / ".env"
    if not env_path.is_file():
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


_load_dotenv()


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


_BACKEND_ALIASES = {
    "indictrans2": "indictrans2",
    "indictrans": "indictrans2",
    "translate": "indictrans2",
    "indicxlit": "indicxlit",
    "xlit": "indicxlit",
    "pytorch": "indicxlit",
    "onnx": "onnx",
}


def normalize_backend(backend, default=None):
    """Normalize a model/backend name or alias to a canonical backend id."""
    if backend is None:
        return default if default is not None else MODEL_BACKEND
    key = str(backend).strip().lower()
    if key in ("", "auto", "default"):
        return default if default is not None else MODEL_BACKEND
    if key not in _BACKEND_ALIASES:
        raise ValueError(
            f"Unsupported model/backend '{backend}'. "
            "Supported: 'indictrans2', 'indicxlit' (or 'pytorch'), 'onnx'"
        )
    return _BACKEND_ALIASES[key]


MODEL_BACKEND = normalize_backend(
    os.environ.get("MODEL_BACKEND", "indictrans2"),
    default="indictrans2",
)
INDICTRANS2_MODEL = os.environ.get(
    "INDICTRANS2_MODEL", "ai4bharat/indictrans2-en-indic-dist-200M"
)
INDICTRANS2_BEAMS = _env_int("INDICTRANS2_BEAMS", 5)

BEAM_WIDTH = _env_int("XLIT_BEAM_WIDTH", 4)
RESCORE = _env_bool("XLIT_RESCORE", True)
USE_DICTIONARY = _env_bool("USE_DICTIONARY", False)
# Convert Latin digits (42) to native-script digits (૪૨ / ४२).
NATIVIZE_NUMERALS = _env_bool("NATIVIZE_NUMERALS", True)


# --------------------------------------------------------------------------- #
# Official AI4Bharat IndicXlit engine (single shared instance for all languages)
# --------------------------------------------------------------------------- #

_SHARED_XLIT_ENGINE = None


def get_xlit_engine():
    """Load the official IndicXlit engine once and share it across languages.

    XlitEngine(["gu", "hi"], ...) loads a single multilingual checkpoint that
    serves both languages, so we do not pay the model load cost twice.
    """
    global _SHARED_XLIT_ENGINE
    if _SHARED_XLIT_ENGINE is None:
        try:
            # pyrefly: ignore[missing-import]
            from ai4bharat.transliteration import XlitEngine
        except ImportError as exc:
            raise RuntimeError(
                "IndicXlit is not installed. Run: pip install ai4bharat-transliteration"
            ) from exc

        print(
            f"[i] Loading AI4Bharat IndicXlit (beam_width={BEAM_WIDTH}, "
            f"rescore={RESCORE}) for ['gu', 'hi'] ..."
        )
        _SHARED_XLIT_ENGINE = XlitEngine(
            ["gu", "hi"],
            beam_width=BEAM_WIDTH,
            rescore=RESCORE,
            src_script_type="en",
        )
        print("[OK] AI4Bharat IndicXlit engine ready (local PyTorch model)")
    return _SHARED_XLIT_ENGINE


def reset_xlit_engine():
    """Drop the cached IndicXlit engine (useful after changing env vars in-process)."""
    global _SHARED_XLIT_ENGINE
    _SHARED_XLIT_ENGINE = None


# --------------------------------------------------------------------------- #
# Official AI4Bharat IndicTrans2 engine (single shared instance for all langs)
# --------------------------------------------------------------------------- #

_SHARED_INDICTRANS2 = None

_INDICTRANS2_LANG_MAP = {
    "gu": "guj_Gujr",
    "hi": "hin_Deva",
}


def get_indictrans2_engine():
    """Load AI4Bharat IndicTrans2 once and share it across languages."""
    global _SHARED_INDICTRANS2
    if _SHARED_INDICTRANS2 is None:
        try:
            # pyrefly: ignore[missing-import]
            import torch
            # pyrefly: ignore[missing-import]
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            # pyrefly: ignore[missing-import]
            from IndicTransToolkit.processor import IndicProcessor
        except ImportError as exc:
            raise RuntimeError(
                "IndicTrans2 dependencies are not installed. "
                "Run: pip install 'transformers>=4.46,<4.52' IndicTransToolkit"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[i] Loading AI4Bharat IndicTrans2 ({INDICTRANS2_MODEL}) on {device} ...")
        tokenizer = AutoTokenizer.from_pretrained(INDICTRANS2_MODEL, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            INDICTRANS2_MODEL,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(device)
        model.eval()
        processor = IndicProcessor(inference=True)
        _SHARED_INDICTRANS2 = (torch, tokenizer, model, processor, device)
        print("[OK] AI4Bharat IndicTrans2 engine ready (local PyTorch model)")
    return _SHARED_INDICTRANS2


def reset_indictrans2_engine():
    """Drop the cached IndicTrans2 engine."""
    global _SHARED_INDICTRANS2
    _SHARED_INDICTRANS2 = None


# --------------------------------------------------------------------------- #
# Official AI4Bharat IndicTrans2 engine (single shared instance for all langs)
# --------------------------------------------------------------------------- #

_SHARED_INDICTRANS2 = None

_INDICTRANS2_LANG_MAP = {
    "gu": "guj_Gujr",
    "hi": "hin_Deva",
}


def get_indictrans2_engine():
    """Load AI4Bharat IndicTrans2 once and share it across languages."""
    global _SHARED_INDICTRANS2
    if _SHARED_INDICTRANS2 is None:
        try:
            # pyrefly: ignore[missing-import]
            import torch
            # pyrefly: ignore[missing-import]
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            # pyrefly: ignore[missing-import]
            from IndicTransToolkit.processor import IndicProcessor
        except ImportError as exc:
            raise RuntimeError(
                "IndicTrans2 dependencies are not installed. "
                "Run: pip install 'transformers>=4.46,<4.52' IndicTransToolkit"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[i] Loading AI4Bharat IndicTrans2 ({INDICTRANS2_MODEL}) on {device} ...")
        tokenizer = AutoTokenizer.from_pretrained(INDICTRANS2_MODEL, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            INDICTRANS2_MODEL,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(device)
        model.eval()
        processor = IndicProcessor(inference=True)
        _SHARED_INDICTRANS2 = (torch, tokenizer, model, processor, device)
        print("[OK] AI4Bharat IndicTrans2 engine ready (local PyTorch model)")
    return _SHARED_INDICTRANS2


def reset_indictrans2_engine():
    """Drop the cached IndicTrans2 engine."""
    global _SHARED_INDICTRANS2
    _SHARED_INDICTRANS2 = None


# Native digit sets for digit nativization
NATIVE_DIGITS = {
    'gu': '૦૧૨૩૪૫૬૭૮૯',
    'hi': '०१२३४५६७८९',
}


def _nativize_digits_for_lang(text, lang, enabled=True):
    if not enabled or not text:
        return text
    digits = NATIVE_DIGITS.get(lang)
    if not digits:
        return text
    return text.translate(str.maketrans('0123456789', digits))


class IndicTrans2Engine:
    """Adapter exposing the same interface as OfficialXlitEngine for IndicTrans2."""

    def __init__(self, lang="gu", nativize_numerals=None):
        self.lang = lang.lower()
        if self.lang not in _INDICTRANS2_LANG_MAP:
            raise ValueError(f"Unsupported IndicTrans2 language '{lang}'")
        self.tgt_lang = _INDICTRANS2_LANG_MAP[self.lang]
        self.nativize_numerals = (
            NATIVIZE_NUMERALS if nativize_numerals is None else bool(nativize_numerals)
        )
        self._bundle = get_indictrans2_engine()

    def translit_sentence(self, text):
        if not text:
            return ""
        torch, tokenizer, model, processor, device = self._bundle
        batch = processor.preprocess_batch([text], src_lang="eng_Latn", tgt_lang=self.tgt_lang)
        inputs = tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=INDICTRANS2_BEAMS,
                num_return_sequences=1,
            )
        decoded = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        out = processor.postprocess_batch(decoded, lang=self.tgt_lang)
        result = out[0] if out else text
        return _nativize_digits_for_lang(result, self.lang, self.nativize_numerals)

    def translit_word(self, word, topk=1):
        res = self.translit_sentence(word)
        return {self.lang: [res] if res else [word]}


class OfficialXlitEngine:
    """Adapter exposing the interface the rest of this module expects."""

    def __init__(self, lang="gu", nativize_numerals=None):
        self.lang = lang.lower()
        self.nativize_numerals = NATIVIZE_NUMERALS if nativize_numerals is None else bool(nativize_numerals)
        self._engine = get_xlit_engine()

    def _nativize_digits(self, text):
        if not self.nativize_numerals:
            return text
        digits = NATIVE_DIGITS.get(self.lang)
        if not digits:
            return text
        table = str.maketrans('0123456789', digits)
        return text.translate(table)

    def translit_word(self, word, topk=1):
        candidates = self._engine.translit_word(
            word, lang_code=self.lang, topk=topk
        )
        out = list(candidates)
        if self.nativize_numerals:
            out = [self._nativize_digits(c) for c in out]
        return {self.lang: out}

    def translit_sentence(self, text):
        result = self._engine.translit_sentence(
            text, lang_code=self.lang,
            transliterate_numerals=self.nativize_numerals,
        )
        if isinstance(result, dict):
            result = result.get(self.lang, text)
        return self._nativize_digits(result)


# --------------------------------------------------------------------------- #
# Legacy ONNX engine (unused by default; kept for benchmarking/comparison)
# --------------------------------------------------------------------------- #

class OnnxXlitEngine:
    """
    Deprecated INT8 ONNX greedy engine from the previous version of this
    project. Only loaded when backend='onnx' is explicitly requested.
    """

    def __init__(self, model_dir: Path, lang: str = "gu"):
        import numpy as np
        # pyrefly: ignore[missing-import]
        import onnxruntime as ort

        self.np = np
        self.ort = ort
        self.lang = lang.lower()
        with open(model_dir / "model_config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        with open(model_dir / "src_vocab.json", "r", encoding="utf-8") as f:
            self.src_vocab = json.load(f)
        with open(model_dir / "tgt_vocab.json", "r", encoding="utf-8") as f:
            self.tgt_vocab = json.load(f)

        self.s2i = {t: i for i, t in enumerate(self.src_vocab)}

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.enc_sess = ort.InferenceSession(
            str(model_dir / "encoder.int8.onnx"),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.dec_sess = ort.InferenceSession(
            str(model_dir / "decoder.int8.onnx"),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

    def translit_word(self, word: str, topk: int = 1) -> dict:
        np = self.np
        ids = [self.cfg["src_lang_token_idx"]] + [
            self.s2i[c] for c in word.lower() if c in self.s2i
        ] + [self.cfg["src_eos_idx"]]
        eo, em = self.enc_sess.run(None, {"src_tokens": np.array([ids], dtype=np.int64)})
        prev = np.array([[self.cfg["decoder_start_token_idx"]]], dtype=np.int64)
        out = []
        for _ in range(40):
            logits, = self.dec_sess.run(None, {
                "prev_output_tokens": prev,
                "encoder_out": eo,
                "encoder_padding_mask": em,
            })
            lp = logits[0].copy()
            lp[self.cfg["tgt_pad_idx"]] = lp[self.cfg["tgt_unk_idx"]] = -np.inf
            nxt = int(lp.argmax())
            if nxt == self.cfg["tgt_eos_idx"]:
                break
            out.append(nxt)
            prev = np.concatenate([prev, [[nxt]]], axis=1)

        res = "".join(
            self.tgt_vocab[i] for i in out
            if not self.tgt_vocab[i].startswith("<")
            and not self.tgt_vocab[i].startswith("__")
        )
        return {self.lang: [res] if res else [word]}


_TRANSLITERATOR_REGISTRY = {}


def get_transliterator(lang="gu", backend=None, use_dictionary=None):
    """Retrieve or cache an AddressTransliterator per (lang, backend, dict mode)."""
    if use_dictionary is None:
        use_dictionary = USE_DICTIONARY
    canonical_backend = normalize_backend(backend)
    key = (lang.lower(), canonical_backend, bool(use_dictionary))
    if key not in _TRANSLITERATOR_REGISTRY:
        _TRANSLITERATOR_REGISTRY[key] = AddressTransliterator(
            lang=lang,
            backend=canonical_backend,
            use_dictionary=use_dictionary,
        )
    return _TRANSLITERATOR_REGISTRY[key]


class AddressTransliterator:
    # Phonetic pronunciation maps for abbreviations (used only in dictionary mode)
    LETTER_MAPS = {
        'gu': {
            'a': 'એ', 'b': 'બી', 'c': 'સી', 'd': 'ડી', 'e': 'ઈ',
            'f': 'એફ', 'g': 'જી', 'h': 'એચ', 'i': 'આઈ', 'j': 'જે',
            'k': 'કે', 'l': 'એલ', 'm': 'એમ', 'n': 'એન', 'o': 'ઓ',
            'p': 'પી', 'q': 'ક્યૂ', 'r': 'આર', 's': 'એસ', 't': 'ટી',
            'u': 'યૂ', 'v': 'વી', 'w': 'ડબલ્યૂ', 'x': 'એક્સ', 'y': 'વાય',
            'z': 'ઝેડ',
        },
        'hi': {
            'a': 'ए', 'b': 'बी', 'c': 'सी', 'd': 'डी', 'e': 'ई',
            'f': 'एफ', 'g': 'जी', 'h': 'एच', 'i': 'आई', 'j': 'जे',
            'k': 'के', 'l': 'एल', 'm': 'एम', 'n': 'एन', 'o': 'ओ',
            'p': 'पी', 'q': 'क्यू', 'r': 'आर', 's': 'एस', 't': 'टी',
            'u': 'यू', 'v': 'वी', 'w': 'डब्ल्यू', 'x': 'एक्स', 'y': 'वाई',
            'z': 'ज़ेड',
        },
    }

    def __init__(self, lang="gu", dict_path=None, use_neural=True,
                 backend=None, use_dictionary=None):
        """
        Args:
            lang: 'gu' (Gujarati) or 'hi' (Hindi).
            dict_path: dictionary JSON (only relevant in dictionary mode).
            use_neural: load the neural model. Required for pure mode.
            backend: 'indictrans2' (default via MODEL_BACKEND), 'indicxlit' (or
                'pytorch'), 'onnx', or None/'auto' (uses MODEL_BACKEND).
            use_dictionary: False (default) bypasses all project rule/dictionary
                logic and sends the address straight to the model. True restores
                the old 3-tier pipeline. None → USE_DICTIONARY env var.
        """
        self.lang = lang.lower()
        self.use_dictionary = USE_DICTIONARY if use_dictionary is None else bool(use_dictionary)
        self.nativize_numerals = NATIVIZE_NUMERALS
        self.letter_map = self.LETTER_MAPS.get(self.lang, self.LETTER_MAPS['gu'])

        # Empty lookups when the dictionary pipeline is bypassed.
        self.words = {}
        self.phrases = {}
        self.prepositions = {}
        self.sorted_preps = []
        self.max_phrase_len = 1
        self._last_dict_mtime = 0

        if self.use_dictionary:
            if dict_path is None:
                dict_file = 'address_terms_hi.json' if self.lang == 'hi' else 'address_terms.json'
                dict_path = Path(__file__).parent / dict_file
            self.dict_path = Path(dict_path)
            self._load_dictionary()
        else:
            self.dict_path = None

        self.engine = None
        self.backend = None
        if use_neural:
            self._load_neural_engine(backend=backend)

        self.cache = {}

    # ------------------------------------------------------------------ #
    # Neural engine loading
    # ------------------------------------------------------------------ #

    def _load_neural_engine(self, backend=None):
        canonical = normalize_backend(backend)
        if canonical == "indictrans2":
            try:
                self.engine = IndicTrans2Engine(
                    lang=self.lang,
                    nativize_numerals=self.nativize_numerals,
                )
                self.backend = "indictrans2"
                return
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Failed to load IndicTrans2 engine: {exc}") from exc

        if canonical == "indicxlit":
            try:
                self.engine = OfficialXlitEngine(
                    lang=self.lang,
                    nativize_numerals=self.nativize_numerals,
                )
                self.backend = "indicxlit"
                return
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Failed to load IndicXlit PyTorch engine: {exc}") from exc

        if canonical == "onnx":
            onnx_dir = Path(__file__).parent / 'onnx_models' / self.lang
            has_onnx = onnx_dir.exists() and (onnx_dir / 'encoder.int8.onnx').exists()
            if not has_onnx:
                raise RuntimeError(f"No legacy ONNX model found at {onnx_dir}")
            try:
                self.engine = OnnxXlitEngine(onnx_dir, lang=self.lang)
                self.backend = "onnx"
                print(f"[OK] Loaded legacy ONNX engine for '{self.lang}'")
                return
            except Exception as exc:
                raise RuntimeError(f"Failed to load legacy ONNX engine: {exc}") from exc

        raise ValueError(f"Unsupported backend '{backend}'")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def transliterate(self, address: str, lang: str = None) -> str:
        """Transliterate a full address into the configured target language."""
        if lang and lang.lower() != self.lang:
            return get_transliterator(
                lang=lang.lower(),
                backend=self.backend or "pytorch",
                use_dictionary=self.use_dictionary,
            ).transliterate(address)

        if not self.use_dictionary:
            return self._transliterate_model_only(address)

        self.reload_dict_if_modified()
        normalized = self.normalize_address(address)
        segments = normalized.split(',')
        results = []
        for seg in segments:
            stripped = seg.strip()
            if stripped:
                result = self._process_segment(stripped)
                if result:
                    results.append(result)
        trailing_comma = "," if address.rstrip().endswith(",") else ""
        return ', '.join(results) + trailing_comma

    # ------------------------------------------------------------------ #
    # Pure-model path (dictionary/rules bypassed)
    # ------------------------------------------------------------------ #

    def _transliterate_model_only(self, address: str) -> str:
        """Send the address directly to IndicXlit, no rules, no dictionaries.

        Uses the official `translit_sentence()` API, which keeps punctuation
        and numerals intact (transliterate_numerals=False) and transliterates
        each Roman word with the configured beam search + rescoring.
        """
        if not address:
            return ""
        key = (self.lang, address)
        if key in self.cache:
            return self.cache[key]

        if self.engine is None:
            raise RuntimeError("No neural engine loaded; cannot run in pure-model mode")

        try:
            output = self.engine.translit_sentence(address)
            if not isinstance(output, str):
                output = str(output)
        except Exception as exc:
            print(f"[!] translit_sentence failed ({exc}); falling back to word-by-word")
            output = self._transliterate_words_only(address)

        self.cache[key] = output
        return output

    def _transliterate_words_only(self, address: str) -> str:
        """Word-by-word fallback that preserves all punctuation/digits verbatim."""
        parts = re.split(r'(\s+)', address)
        out = []
        for part in parts:
            if part.isalpha():
                try:
                    candidates = self.engine.translit_word(part, topk=1).get(self.lang, [])
                    out.append(candidates[0] if candidates else part)
                except Exception:
                    out.append(part)
            else:
                out.append(part)
        return ''.join(out)

    # ------------------------------------------------------------------ #
    # Legacy dictionary pipeline (only when use_dictionary=True)
    # ------------------------------------------------------------------ #

    def _load_dictionary(self):
        """Read and parse dictionary JSON into lookup tables."""
        with open(self.dict_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.words = {k.lower(): v for k, v in data.get('words', {}).items()}
        self.phrases = {k.lower(): v for k, v in data.get('phrases', {}).items()}
        self.prepositions = {k.lower(): v for k, v in data.get('prepositions', {}).items()}
        self.sorted_preps = sorted(self.prepositions.keys(), key=len, reverse=True)
        self.max_phrase_len = max((len(k.split()) for k in self.phrases), default=1)
        self._last_dict_mtime = self.dict_path.stat().st_mtime if self.dict_path.exists() else 0

    def reload_dict_if_modified(self):
        """Hot-reload dictionary if the file was modified on disk."""
        if self.dict_path and self.dict_path.exists():
            current_mtime = self.dict_path.stat().st_mtime
            if current_mtime > self._last_dict_mtime:
                self._load_dictionary()
                print(
                    f"[i] Reloaded {self.dict_path.name} "
                    f"({len(self.words)} words, {len(self.phrases)} phrases, "
                    f"{len(self.prepositions)} preps)"
                )

    def normalize_address(self, address: str) -> str:
        """Clean, normalize punctuation, and handle spacing around prepositions."""
        if not address:
            return address

        address = re.sub(r',([^\s\d])', r', \1', address)
        address = re.sub(r'(\b[a-zA-Z]{2,})\.([a-zA-Z])', r'\1. \2', address)
        address = re.sub(
            r'\b(opp|nr|behind|b/h|near|beside):(\s*)([a-zA-Z])',
            r'\1. \3', address, flags=re.IGNORECASE,
        )

        new_segments = []
        for seg in address.split(','):
            stripped = seg.strip()
            if not stripped:
                continue
            words = stripped.split()
            if len(words) > 2:
                split_idx = -1
                for idx in range(1, len(words)):
                    w_full = words[idx].lower()
                    w_clean = words[idx].lower().rstrip('.,')
                    prev_clean = words[idx - 1].lower().rstrip('.,')
                    if (w_full in self.prepositions or w_clean in self.prepositions) and (
                        prev_clean not in self.prepositions
                    ):
                        split_idx = idx
                        break
                if split_idx != -1:
                    new_segments.append(' '.join(words[:split_idx]))
                    new_segments.append(' '.join(words[split_idx:]))
                    continue
            new_segments.append(stripped)

        return ', '.join(new_segments)

    def _process_segment(self, segment: str) -> str:
        text = segment.strip()
        preps_found = []

        while text:
            matched = False
            text_lower = text.lower()
            for prep in self.sorted_preps:
                if text_lower == prep:
                    preps_found.append(self.prepositions[prep])
                    text = ""
                    matched = True
                    break
                elif text_lower.startswith(prep + ' '):
                    preps_found.append(self.prepositions[prep])
                    text = text[len(prep):].strip()
                    matched = True
                    break
            if not matched:
                break

        trans_text = self._transliterate_text(text) if text else ""
        if preps_found:
            if trans_text:
                return f"{trans_text} {preps_found[0]}"
            return preps_found[0]
        return trans_text

    def _transliterate_text(self, text: str) -> str:
        words = text.split()
        if not words:
            return text

        result = []
        i = 0
        while i < len(words):
            matched_phrase = False
            max_n = min(self.max_phrase_len, len(words) - i)
            for n in range(max_n, 1, -1):
                phrase_key = ' '.join(w.lower() for w in words[i:i + n])
                if phrase_key in self.phrases:
                    result.append(self.phrases[phrase_key])
                    i += n
                    matched_phrase = True
                    break
            if matched_phrase:
                continue
            tok = self._transliterate_token(words[i])
            if tok:
                result.append(tok)
            i += 1
        return ' '.join(result)

    def _transliterate_token(self, token: str) -> str:
        if any(c.isdigit() for c in token):
            return token
        clean_key = token.lower().rstrip('.,')
        if clean_key in self.words:
            return self.words[clean_key]
        stripped = token.rstrip('.')
        has_no_vowels = not any(c in 'aeiouy' for c in stripped.lower())
        if stripped.isalpha() and (
            (stripped.isupper() and len(stripped) < 5)
            or (2 <= len(stripped) <= 4 and has_no_vowels)
        ):
            suffix = token[len(stripped):]
            return ''.join(self.letter_map.get(c.lower(), c) for c in stripped) + suffix
        if '.' in token:
            dot_parts = [p for p in token.split('.') if p]
            if len(dot_parts) >= 2 and all(len(p) == 1 and p.isalpha() for p in dot_parts):
                trailing_dot = '.' if token.endswith('.') else ''
                return '.'.join(self.letter_map.get(p.lower(), p) for p in dot_parts) + trailing_dot
        if '-' in token:
            parts = token.split('-')
            return '-'.join(self._transliterate_word(p) for p in parts if p)
        return self._transliterate_word(token)

    def _transliterate_word(self, word: str) -> str:
        if not word:
            return word
        key = word.lower()
        if key in self.words:
            return self.words[key]
        if self.engine:
            if word not in self.cache:
                try:
                    result = self.engine.translit_word(word, topk=1)
                    candidates = result.get(self.lang, [])
                    self.cache[word] = candidates[0] if candidates else word
                except Exception:
                    self.cache[word] = word
            return self.cache[word]
        return word

    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        return {
            'dictionary_words': len(self.words),
            'dictionary_phrases': len(self.phrases),
            'prepositions': len(self.prepositions),
            'neural_engine': 'loaded' if self.engine else 'not available',
            'backend': self.backend,
            'use_dictionary': self.use_dictionary,
            'beam_width': BEAM_WIDTH,
            'rescore': RESCORE,
            'nativize_numerals': self.nativize_numerals,
            'cached_neural_results': len(self.cache),
        }


# ====================================================================== #
# CLI
# ====================================================================== #

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')

    args = sys.argv[1:]
    target_lang = "gu"
    use_dictionary = USE_DICTIONARY
    selected_backend = None

    if "--lang" in args:
        idx = args.index("--lang")
        if idx + 1 < len(args):
            target_lang = args[idx + 1].lower()
            args = args[:idx] + args[idx + 2:]
    elif "-l" in args:
        idx = args.index("-l")
        if idx + 1 < len(args):
            target_lang = args[idx + 1].lower()
            args = args[:idx] + args[idx + 2:]

    for flag in ("--model", "--backend", "-m"):
        if flag in args:
            idx = args.index(flag)
            if idx + 1 < len(args):
                selected_backend = args[idx + 1]
                args = args[:idx] + args[idx + 2:]

    if "--dictionary" in args:
        use_dictionary = True
        args.remove("--dictionary")
    if "--no-dictionary" in args:
        use_dictionary = False
        args.remove("--no-dictionary")

    t = AddressTransliterator(
        lang=target_lang,
        backend=selected_backend,
        use_dictionary=use_dictionary,
    )
    lang_name = "Gujarati" if target_lang == "gu" else "Hindi"

    print("=" * 60)
    print(f"Address Transliterator (English -> {lang_name})")
    print("=" * 60)

    stats = t.get_stats()
    print(f"Backend          : {stats['backend']} (beam={stats['beam_width']}, rescore={stats['rescore']})")
    print(f"Use dictionary   : {stats['use_dictionary']}")
    print(f"Neural engine    : {stats['neural_engine']}")
    print("=" * 60)

    if args:
        address = ' '.join(args)
        print(f"\nInput  : {address}")
        print(f"Output : {t.transliterate(address)}")
    else:
        samples = [
            "B-401,naman park,behind vastral party plot,odhav road,vastral",
            "rajat banglow ni same",
            "adarsh lifestyle",
            "101, KD hospital opposite main road",
            "shivam society, near city hospital, sector 7",
            "A-12, sarthak residency, near civil hospital, navrangpura",
            "302, swastik apartment, beside anand park",
        ]
        tag = "GU" if target_lang == "gu" else "HI"
        for s in samples:
            print(f"\n  EN : {s}")
            print(f"  {tag} : {t.transliterate(s)}")
        print()

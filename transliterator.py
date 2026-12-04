"""
Address Transliterator: English → Gujarati (Phonetic)

Hybrid approach:
  1. Dictionary lookup (phrases → words) — 100% accurate for known terms
  2. AI4Bharat IndicXlit neural model — handles unknown words (proper nouns, names)

Key feature: Restructures English prepositions into Gujarati postpositions.
  English:  "behind vastral party plot"
  Gujarati: "વસ્ત્રાલ પાર્ટી પ્લોટ ની પાછળ"
"""

import json
import re
import sys
from pathlib import Path


class OnnxXlitEngine:
    """
    Lightweight, fast ONNX runtime inference engine for IndicXlit (Gujarati, Hindi, etc.).
    Uses ~80 MB RAM compared to PyTorch's ~470 MB.
    """
    def __init__(self, model_dir: Path, lang: str = "gu"):
        import numpy as np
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
            providers=["CPUExecutionProvider"]
        )
        self.dec_sess = ort.InferenceSession(
            str(model_dir / "decoder.int8.onnx"),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )

    def translit_word(self, word: str, topk: int = 1) -> dict:
        """Transliterate a single word using the ONNX model."""
        np = self.np
        ids = [self.cfg["src_lang_token_idx"]] + [self.s2i[c] for c in word.lower() if c in self.s2i] + [self.cfg["src_eos_idx"]]
        eo, em = self.enc_sess.run(None, {"src_tokens": np.array([ids], dtype=np.int64)})
        prev = np.array([[self.cfg["decoder_start_token_idx"]]], dtype=np.int64)
        out = []
        for _ in range(40):
            logits, = self.dec_sess.run(None, {
                "prev_output_tokens": prev,
                "encoder_out": eo,
                "encoder_padding_mask": em
            })
            lp = logits[0].copy()
            lp[self.cfg["tgt_pad_idx"]] = lp[self.cfg["tgt_unk_idx"]] = -np.inf
            nxt = int(lp.argmax())
            if nxt == self.cfg["tgt_eos_idx"]:
                break
            out.append(nxt)
            prev = np.concatenate([prev, [[nxt]]], axis=1)

        res = "".join(self.tgt_vocab[i] for i in out if not self.tgt_vocab[i].startswith("<") and not self.tgt_vocab[i].startswith("__"))
        return {self.lang: [res] if res else [word]}


_TRANSLITERATOR_REGISTRY = {}

def get_transliterator(lang: str = "gu", backend: str = "auto") -> "AddressTransliterator":
    """Helper function to retrieve or cache an AddressTransliterator per language."""
    key = (lang.lower(), backend)
    if key not in _TRANSLITERATOR_REGISTRY:
        _TRANSLITERATOR_REGISTRY[key] = AddressTransliterator(lang=lang, backend=backend)
    return _TRANSLITERATOR_REGISTRY[key]


class AddressTransliterator:
    # Phonetic pronunciation maps for abbreviations (e.g. KD -> કેડી / केडी)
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
        }
    }

    def __init__(self, lang="gu", dict_path=None, use_neural=True, backend="auto"):
        """
        Initialize the transliterator.

        Args:
            lang: Language code ('gu' for Gujarati, 'hi' for Hindi). Defaults to 'gu'.
            dict_path: Path to dictionary JSON. If None, auto-selects by language.
            use_neural: If True, loads neural engine as fallback for unknown words.
            backend: 'auto' (prefers ONNX if available, else PyTorch), 'onnx', or 'pytorch'.
        """
        self.lang = lang.lower()
        if dict_path is None:
            dict_file = 'address_terms_hi.json' if self.lang == 'hi' else 'address_terms.json'
            dict_path = Path(__file__).parent / dict_file

        self.dict_path = Path(dict_path)
        self.letter_map = self.LETTER_MAPS.get(self.lang, self.LETTER_MAPS['gu'])
        self._load_dictionary()

        # Neural engine (optional)
        self.engine = None
        self.backend = None
        if use_neural:
            self._load_neural_engine(backend=backend)

        # Cache for neural results to avoid re-computation
        self.cache = {}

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
                print(f"[i] Reloaded {self.dict_path.name} ({len(self.words)} words, {len(self.phrases)} phrases, {len(self.prepositions)} preps)")

    def _load_neural_engine(self, backend="auto"):
        """Load ONNX or PyTorch IndicXlit engine for this language."""
        onnx_dir = Path(__file__).parent / 'onnx_models' / self.lang
        has_onnx = onnx_dir.exists() and (onnx_dir / 'encoder.int8.onnx').exists()

        # 1. Try ONNX backend first if requested or auto-detected
        if backend in ("auto", "onnx") and has_onnx:
            try:
                self.engine = OnnxXlitEngine(onnx_dir, lang=self.lang)
                self.backend = "onnx"
                print(f"[OK] Loaded IndicXlit ONNX engine for '{self.lang}' (~80 MB RAM mode)")
                return
            except Exception as e:
                print(f"[!] ONNX engine failed to load for '{self.lang}': {e}")
                if backend == "onnx":
                    return

        # 2. PyTorch backend fallback
        try:
            import torch
            _original_load = torch.load
            def _patched_load(*args, **kwargs):
                kwargs.setdefault('weights_only', False)
                return _original_load(*args, **kwargs)
            torch.load = _patched_load

            from ai4bharat.transliteration import XlitEngine
            self.engine = XlitEngine(self.lang, beam_width=4, rescore=False)
            self.backend = "pytorch"
            print(f"[OK] AI4Bharat IndicXlit engine loaded for '{self.lang}' (PyTorch mode)")
        except ImportError:
            print("[!] Neural dependencies not installed. Dictionary-only mode.")
        except Exception as e:
            print(f"[!] Neural engine failed for '{self.lang}': {e}")

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def transliterate(self, address: str, lang: str = None) -> str:
        """
        Transliterate a full address from English to Gujarati or Hindi.

        The address is split by commas. Each segment is processed independently:
          - Prepositions at the start are restructured into postpositions.
          - Known words/phrases use the dictionary.
          - Unknown words use the neural model.
          - Numbers and alphanumeric codes (B-401) are kept as-is.

        Args:
            address: English address string (e.g. "B-401,naman park,behind vastral party plot")
            lang: Optional target language override ('gu' or 'hi').

        Returns:
            Transliterated address string.
        """
        if lang and lang.lower() != self.lang:
            return get_transliterator(lang=lang.lower(), backend=self.backend or "auto").transliterate(address)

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
    #  Internal pipeline                                                  #
    # ------------------------------------------------------------------ #

    def normalize_address(self, address: str) -> str:
        """
        Clean, normalize punctuation, and handle spacing around prepositions.
        - Ensures space after commas (except inside numbers like 1,000)
        - Ensures space after abbreviation periods (e.g. "Opp.Sola" -> "Opp. Sola", "nr.City" -> "nr. City")
        - Normalizes colons after prepositions (e.g. "opp: Sola" -> "opp. Sola")
        - Detects prepositions appearing mid-clause without a comma and cleanly splits them into clauses.
        """
        if not address:
            return address

        # 1. Add space after commas (e.g. "A-101,the" -> "A-101, the")
        address = re.sub(r',([^\s\d])', r', \1', address)

        # 2. Add space after multi-letter abbreviations with period (e.g. "Opp.Sola" -> "Opp. Sola", "nr.City" -> "nr. City")
        address = re.sub(r'(\b[a-zA-Z]{2,})\.([a-zA-Z])', r'\1. \2', address)

        # 3. Colons after prepositions (e.g. "opp: Sola" -> "opp. Sola")
        address = re.sub(r'\b(opp|nr|behind|b/h|near|beside):(\s*)([a-zA-Z])', r'\1. \3', address, flags=re.IGNORECASE)

        # 4. If a preposition appears mid-clause without a comma, insert comma to form a separate clause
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
                    prev_clean = words[idx-1].lower().rstrip('.,')
                    if (w_full in self.prepositions or w_clean in self.prepositions) and (prev_clean not in self.prepositions):
                        split_idx = idx
                        break
                if split_idx != -1:
                    new_segments.append(' '.join(words[:split_idx]))
                    new_segments.append(' '.join(words[split_idx:]))
                    continue
            new_segments.append(stripped)

        return ', '.join(new_segments)

    def _process_segment(self, segment: str) -> str:
        """
        Process a single comma-separated address segment.
        Handles single or stacked prepositions (e.g. "opp. nr. City Hospital").
        """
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
        """
        Transliterate a piece of text using phrase matching, word lookup,
        and neural fallback.

        Processing order:
          1. Try longest phrase match first (e.g. "party plot" → "પાર્ટી પ્લોટ")
          2. Single word dictionary lookup (e.g. "road" → "રોડ")
          3. Neural transliteration for unknown words (e.g. "naman" → "નમન")
        """
        words = text.split()
        if not words:
            return text

        result = []
        i = 0

        while i < len(words):
            # --- 1. Try phrase match (longest first) ---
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

            # --- 2. Single token (word / number / code) ---
            tok = self._transliterate_token(words[i])
            if tok:  # omits empty string mappings like 'the' -> ''
                result.append(tok)
            i += 1

        return ' '.join(result)

    # English letter → Gujarati phonetic pronunciation (how you "say" the letter)
    LETTER_MAP = {
        'a': 'એ', 'b': 'બી', 'c': 'સી', 'd': 'ડી', 'e': 'ઈ',
        'f': 'એફ', 'g': 'જી', 'h': 'એચ', 'i': 'આઈ', 'j': 'જે',
        'k': 'કે', 'l': 'એલ', 'm': 'એમ', 'n': 'એન', 'o': 'ઓ',
        'p': 'પી', 'q': 'ક્યૂ', 'r': 'આર', 's': 'એસ', 't': 'ટી',
        'u': 'યૂ', 'v': 'વી', 'w': 'ડબલ્યૂ', 'x': 'એક્સ',
        'y': 'વાય', 'z': 'ઝેડ',
    }

    def _transliterate_token(self, token: str) -> str:
        """
        Transliterate a single token.

        Rules:
          - Contains any digit → keep as-is (B-401, 101, 7A, etc.)
          - ALL CAPS, short (≤5 chars) → abbreviation, spell out each letter
            e.g. KD → કેડી, NH → એનએચ, AC → એસી
          - Hyphenated without digits → split, transliterate each part, rejoin
          - Otherwise → dictionary lookup or neural fallback
        """
        # Numbers and alphanumeric codes stay in English
        if any(c.isdigit() for c in token):
            return token

        # Direct dictionary check before abbreviation mapping (so 'nr' or 'opp' don't become letter initials)
        clean_key = token.lower().rstrip('.,')
        if clean_key in self.words:
            return self.words[clean_key]

        # Abbreviations: ALL UPPERCASE and short → spell out each letter
        # e.g. "KD" → "કેડી" / "केडी", "NH" → "એનએચ" / "एनएच"
        if token.isupper() and token.isalpha() and len(token) <= 5:
            return ''.join(self.letter_map.get(c.lower(), c) for c in token)

        # Hyphenated words without digits: transliterate each part
        if '-' in token:
            parts = token.split('-')
            return '-'.join(self._transliterate_word(p) for p in parts if p)

        return self._transliterate_word(token)

    def _transliterate_word(self, word: str) -> str:
        """
        Transliterate a single alphabetic word.

        Lookup order:
          1. Dictionary
          2. Neural model (AI4Bharat IndicXlit)
          3. Return original word unchanged (if nothing else works)
        """
        if not word:
            return word

        key = word.lower()

        # Dictionary lookup
        if key in self.words:
            return self.words[key]

        # Neural transliteration
        if self.engine:
            if key not in self.cache:
                try:
                    result = self.engine.translit_word(key, topk=1)
                    candidates = result.get(self.lang, [])
                    self.cache[key] = candidates[0] if candidates else word
                except Exception:
                    self.cache[key] = word
            return self.cache[key]

        # No neural engine — return original word
        return word

    # ------------------------------------------------------------------ #
    #  Utilities                                                          #
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        """Return stats about the transliterator's dictionary and cache."""
        return {
            'dictionary_words': len(self.words),
            'dictionary_phrases': len(self.phrases),
            'prepositions': len(self.prepositions),
            'neural_engine': 'loaded' if self.engine else 'not available',
            'cached_neural_results': len(self.cache),
        }


# ====================================================================== #
#  CLI                                                                    #
# ====================================================================== #

if __name__ == '__main__':
    # Force UTF-8 output on Windows console
    sys.stdout.reconfigure(encoding='utf-8')

    args = sys.argv[1:]
    target_lang = "gu"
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

    t = AddressTransliterator(lang=target_lang)
    lang_name = "Gujarati" if target_lang == "gu" else "Hindi"

    print("=" * 60)
    print(f"Address Transliterator (English -> {lang_name})")
    print("=" * 60)

    stats = t.get_stats()
    print(f"Dictionary: {stats['dictionary_words']} words, "
          f"{stats['dictionary_phrases']} phrases, "
          f"{stats['prepositions']} prepositions")
    print(f"Neural engine: {stats['neural_engine']}")
    print("=" * 60)

    if args:
        # Process command-line argument
        address = ' '.join(args)
        print(f"\nInput  : {address}")
        print(f"Output : {t.transliterate(address)}")
    else:
        # Run sample addresses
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
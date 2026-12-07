#!/usr/bin/env python3
"""Offline Auto-Dictionary Expander (Approach 2).

Reads queued addresses from `pending_addresses.jsonl` (or `--input <file>`),
compares IndicXlit vs IndicTrans2 on frequent unknown words, applies automatic
consonant-skeleton and location-tail guardrails, merges accepted entries into
`address_terms.json` / `address_terms_hi.json` (with `.bak` backups), writes
`auto_dict_log.json`, and deletes the claimed queue file only after success.

Usage:
    python expand_dictionary.py
    python expand_dictionary.py --lang gu --min-freq 2
    python expand_dictionary.py --input ahmedabad_150_addresses.json --lang gu --dry-run
"""

import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from transliterator import IndicTrans2Engine, OfficialXlitEngine

BASE_DIR = Path(__file__).parent

# Gujarati & Devanagari vowel/matra/sign codepoints stripped for consonant skeletons
_GUJARATI_STRIP = set(
    "અઆઇઈઉઊઋએઐઓઔઍઑ"
    "ાિીુૂૃૅેૈૉોૌ્ંઃઁ"
    "૦૧૨૩૪૫૬૭૮૯"
)
_HINDI_STRIP = set(
    "अआइईउऊऋएऐओऔऍऑ"
    "ािीुूृॅेैॉोौ्ंःँ़"
    "०१२३४५६७८९"
)

_GUJARATI_EQUIV = str.maketrans({"શ": "સ", "ષ": "સ", "ણ": "ન"})
_HINDI_EQUIV = str.maketrans({"श": "स", "ष": "स", "ण": "न"})


def consonant_skeleton(text: str, lang: str) -> str:
    """Return a normalized consonant-only skeleton for phonetic comparison."""
    if not text:
        return ""
    strip_set = _GUJARATI_STRIP if lang == "gu" else _HINDI_STRIP
    equiv = _GUJARATI_EQUIV if lang == "gu" else _HINDI_EQUIV
    cleaned = "".join(ch for ch in text.strip() if ch not in strip_set and not ch.isspace())
    return cleaned.translate(equiv)


def skeleton_similarity(xlit_out: str, it2_out: str, lang: str) -> float:
    """Compute 0.0-1.0 similarity between two Indic strings' consonant skeletons."""
    s1 = consonant_skeleton(xlit_out, lang)
    s2 = consonant_skeleton(it2_out, lang)
    if not s1 or not s2:
        return 0.0
    return SequenceMatcher(None, s1, s2).ratio()


def _dict_path_for_lang(lang: str) -> Path:
    filename = "address_terms_hi.json" if lang == "hi" else "address_terms.json"
    return BASE_DIR / filename


def _load_dict_data(path: Path) -> tuple[dict, set[str]]:
    if not path.is_file():
        return {"prepositions": {}, "phrases": {}, "words": {}}, set()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    existing = set()
    for section in ("prepositions", "phrases", "words"):
        for k in data.get(section, {}):
            existing.add(k.strip().lower())
    return data, existing


def _extract_word_stats(addresses: list[str]) -> dict[str, dict]:
    """Count word frequency and final-segment ratio across addresses."""
    total_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()

    for addr in addresses:
        if not isinstance(addr, str) or not addr.strip():
            continue
        segments = [s.strip() for s in addr.split(",") if s.strip()]
        if not segments:
            continue
        for idx, seg in enumerate(segments):
            is_final = idx == len(segments) - 1
            for raw_tok in re.findall(r"[A-Za-z0-9\-']+", seg):
                tok = raw_tok.strip("-'").lower()
                # Skip short tokens, digits, and alphanumeric codes (e.g. b-401)
                if len(tok) <= 2 or not tok.isalpha():
                    continue
                total_counts[tok] += 1
                if is_final:
                    final_counts[tok] += 1

    return {
        word: {
            "count": count,
            "final_count": final_counts[word],
            "final_ratio": final_counts[word] / count,
        }
        for word, count in total_counts.items()
    }


def evaluate_candidate(
    word: str,
    xlit_out: str,
    it2_out: str,
    lang: str,
    stats: dict,
    existing_keys: set[str],
    similarity_threshold: float = 0.65,
    tail_min_count: int = 5,
    tail_min_ratio: float = 0.70,
) -> tuple[str, str, float]:
    """Decide whether to accept, reject, or skip a candidate word.

    Returns (decision, reason, similarity_score) where decision is one of
    'accept', 'reject', or 'skip'.
    """
    key = word.strip().lower()
    if key in existing_keys:
        return "skip", "already_in_dictionary", 1.0

    xlit_clean = (xlit_out or "").strip()
    it2_clean = (it2_out or "").strip()
    if not it2_clean or it2_clean.isascii():
        return "reject", "invalid_or_ascii_teacher_output", 0.0

    if xlit_clean == it2_clean:
        return "skip", "models_agree", 1.0

    sim = skeleton_similarity(xlit_clean, it2_clean, lang)
    if sim >= similarity_threshold:
        return "accept", "phonetic_match", round(sim, 3)

    if (
        stats.get("count", 0) >= tail_min_count
        and stats.get("final_ratio", 0.0) >= tail_min_ratio
    ):
        return "accept", "location_tail_exception", round(sim, 3)

    return "reject", "low_phonetic_similarity", round(sim, 3)


def _load_addresses_from_file(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    addresses: list[str] = []

    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, str):
                    addresses.append(obj)
                elif isinstance(obj, dict) and isinstance(obj.get("address"), str):
                    addresses.append(obj["address"])
    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("addresses"), list):
            items = data["addresses"]
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError(f"Unsupported JSON structure in {path}")
        for item in items:
            if isinstance(item, str):
                addresses.append(item)
            elif isinstance(item, dict) and isinstance(item.get("address"), str):
                addresses.append(item["address"])
    elif suffix == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "address" in reader.fieldnames:
                for row in reader:
                    if row.get("address"):
                        addresses.append(row["address"])
            else:
                f.seek(0)
                for row in csv.reader(f):
                    if row:
                        addresses.append(row[0])
    else:
        with open(path, "r", encoding="utf-8") as f:
            addresses = [line.strip() for line in f if line.strip()]

    return [a.strip() for a in addresses if isinstance(a, str) and a.strip()]


def _claim_queue_file(queue_path: Path, dry_run: bool) -> tuple[Path | None, bool]:
    """Claim pending_addresses.jsonl atomically as .processing.jsonl unless dry_run."""
    processing_path = queue_path.with_name(f"{queue_path.stem}.processing{queue_path.suffix}")
    if dry_run:
        if processing_path.is_file():
            return processing_path, False
        return (queue_path if queue_path.is_file() else None), False

    if processing_path.is_file():
        return processing_path, True

    if queue_path.is_file():
        os.replace(queue_path, processing_path)
        return processing_path, True

    return None, False


def _save_dict_with_backup(path: Path, data: dict) -> None:
    if path.is_file():
        shutil.copy2(path, path.with_name(f"{path.name}.bak"))
    tmp_path = path.with_name(f"{path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def expand_dictionaries(
    addresses: list[str],
    langs: list[str],
    min_freq: int = 2,
    similarity_threshold: float = 0.65,
    dry_run: bool = False,
    log_path: Path | None = None,
) -> dict:
    """Run IndicXlit vs IndicTrans2 over addresses and update target dictionaries."""
    word_stats = _extract_word_stats(addresses)
    candidates = [
        (word, st) for word, st in word_stats.items() if st["count"] >= min_freq
    ]
    candidates.sort(key=lambda item: item[1]["count"], reverse=True)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_addresses": len(addresses),
        "unique_words": len(word_stats),
        "candidate_words": len(candidates),
        "min_freq": min_freq,
        "similarity_threshold": similarity_threshold,
        "dry_run": dry_run,
        "languages": {},
    }

    for lang in langs:
        dict_path = _dict_path_for_lang(lang)
        dict_data, existing_keys = _load_dict_data(dict_path)

        xlit = OfficialXlitEngine(lang=lang, nativize_numerals=False)
        it2 = IndicTrans2Engine(lang=lang, nativize_numerals=False)

        accepted = []
        rejected = []
        skipped_count = 0

        for word, st in candidates:
            if word in existing_keys:
                skipped_count += 1
                continue

            xlit_res = xlit.translit_word(word, topk=1).get(lang, [word])
            xlit_out = xlit_res[0] if xlit_res else word
            it2_out = it2.translit_sentence(word).strip().rstrip(".।")

            decision, reason, sim = evaluate_candidate(
                word=word,
                xlit_out=xlit_out,
                it2_out=it2_out,
                lang=lang,
                stats=st,
                existing_keys=existing_keys,
                similarity_threshold=similarity_threshold,
            )

            entry = {
                "word": word,
                "count": st["count"],
                "xlit": xlit_out,
                "indictrans2": it2_out,
                "similarity": sim,
                "reason": reason,
            }

            if decision == "accept":
                accepted.append(entry)
                if not dry_run:
                    dict_data.setdefault("words", {})[word] = it2_out
                    existing_keys.add(word)
            elif decision == "reject":
                rejected.append(entry)
            else:
                skipped_count += 1

        if accepted and not dry_run:
            _save_dict_with_backup(dict_path, dict_data)

        summary["languages"][lang] = {
            "dictionary": dict_path.name,
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "skipped_count": skipped_count,
            "accepted": accepted,
            "rejected": rejected,
        }

    if log_path is not None and not dry_run:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            f.write("\n")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Offline Auto-Dictionary Expander")
    parser.add_argument("--input", type=str, default=None, help="Optional .jsonl/.json/.csv/.txt file")
    parser.add_argument("--lang", choices=["gu", "hi", "all"], default="all", help="Target language(s)")
    parser.add_argument("--min-freq", type=int, default=2, help="Minimum word frequency")
    parser.add_argument("--similarity-threshold", type=float, default=0.65, help="Skeleton similarity threshold")
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving or clearing queue")
    args = parser.parse_args()

    langs = ["gu", "hi"] if args.lang == "all" else [args.lang]
    claimed_processing = False
    source_path: Path | None = None

    if args.input:
        source_path = Path(args.input)
        if not source_path.is_absolute():
            source_path = BASE_DIR / source_path
        if not source_path.is_file():
            raise SystemExit(f"Input file not found: {source_path}")
    else:
        raw_queue = os.environ.get("PENDING_ADDRESSES_FILE", "pending_addresses.jsonl")
        queue_path = Path(raw_queue)
        if not queue_path.is_absolute():
            queue_path = BASE_DIR / queue_path
        source_path, claimed_processing = _claim_queue_file(queue_path, dry_run=args.dry_run)
        if source_path is None:
            print("[i] No pending addresses found. Nothing to do.")
            return

    addresses = _load_addresses_from_file(source_path)
    if not addresses:
        print(f"[i] No valid addresses in {source_path.name}.")
        if claimed_processing and not args.dry_run:
            source_path.unlink(missing_ok=True)
        return

    summary = expand_dictionaries(
        addresses=addresses,
        langs=langs,
        min_freq=args.min_freq,
        similarity_threshold=args.similarity_threshold,
        dry_run=args.dry_run,
        log_path=BASE_DIR / "auto_dict_log.json",
    )

    if claimed_processing and not args.dry_run:
        source_path.unlink(missing_ok=True)

    print(
        f"[OK] Processed {summary['total_addresses']} addresses "
        f"({summary['candidate_words']} candidates, dry_run={args.dry_run})"
    )
    for lang, info in summary["languages"].items():
        print(
            f"  [{lang}] accepted={info['accepted_count']} "
            f"rejected={info['rejected_count']} skipped={info['skipped_count']}"
        )
        for item in info["accepted"][:15]:
            print(
                f"    + {item['word']}: {item['xlit']} -> {item['indictrans2']} "
                f"({item['reason']}, sim={item['similarity']})"
            )


if __name__ == "__main__":
    main()

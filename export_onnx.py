#!/usr/bin/env python3
"""
Convert AI4Bharat IndicXlit (English -> Gujarati) to ONNX INT8.
Based on open-source conversion script for IndicXlit.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.stdout.reconfigure(encoding='utf-8')

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# PyTorch >= 2.6 compat
# ---------------------------------------------------------------------------
_orig_torch_load = torch.load

def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)

torch.load = _torch_load_compat

DEFAULT_TEST_WORDS = [
    "adarsh", "vastral", "rajat", "shreeji", "naman", "odhav", "nikol", "maninagar"
]

# ---------------------------------------------------------------------------
# Wrappers
# ---------------------------------------------------------------------------
def _get_enc_out(out):
    eo = out["encoder_out"]
    eo = eo[0] if isinstance(eo, list) else eo
    pm = out.get("encoder_padding_mask")
    if isinstance(pm, list):
        pm = pm[0] if len(pm) > 0 else None
    return eo, pm


class EncoderWrapper(nn.Module):
    def __init__(self, encoder, pad_idx, eos_idx):
        super().__init__()
        self.encoder = encoder
        self.pad_idx = pad_idx
        self.eos_idx = eos_idx

    def forward(self, src_tokens):
        src_lengths = ((src_tokens != self.eos_idx) &
                       (src_tokens != self.pad_idx)).sum(dim=1).long()
        out = self.encoder(src_tokens, src_lengths=src_lengths)
        enc_out, mask = _get_enc_out(out)
        if mask is None:
            mask = torch.zeros(src_tokens.size(0), src_tokens.size(1),
                               dtype=torch.bool, device=src_tokens.device)
        return enc_out, mask


class DecoderWrapper(nn.Module):
    """Stateless decoder returning logits at the last position only."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, prev_output_tokens, encoder_out, encoder_padding_mask):
        enc = {
            "encoder_out": [encoder_out],
            "encoder_padding_mask": [encoder_padding_mask],
            "encoder_embedding": [], "encoder_states": [],
            "src_tokens": [], "src_lengths": [],
        }
        decoder_out, _ = self.decoder(
            prev_output_tokens=prev_output_tokens,
            encoder_out=enc,
        )
        return decoder_out[:, -1, :]


def patch_future_mask():
    from fairseq.models.transformer.transformer_decoder import TransformerDecoderBase

    def buffered_future_mask(self, tensor):
        dim = tensor.size(0)
        mask_bool = torch.ones(dim, dim, dtype=torch.bool,
                               device=tensor.device).triu_(1)
        mask = torch.zeros(dim, dim, dtype=tensor.dtype, device=tensor.device)
        return mask.masked_fill(mask_bool, float("-inf"))

    TransformerDecoderBase.buffered_future_mask = buffered_future_mask


def main():
    ap = argparse.ArgumentParser(
        description="Convert AI4Bharat IndicXlit (en -> Indic) to ONNX INT8.")
    ap.add_argument("--lang", default="gu",
                    help="IndicXlit language code, e.g. gu, hi")
    ap.add_argument("--out", default=None,
                    help="Output directory (default ./onnx_models/<lang>)")
    ap.add_argument("--test-words", nargs="*", default=None,
                    help="Roman words for the sanity checks")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--max-len", type=int, default=100,
                    help="Decode step cap in the sanity checks")
    ap.add_argument("--no-quantize", action="store_true",
                    help="Export fp32 only, skip INT8 dynamic quantization")
    ap.add_argument("--keep-fp32", action="store_true", default=False,
                    help="Keep the fp32 graphs alongside the INT8 ones")
    args = ap.parse_args()

    lang = args.lang
    lang_tok = f"__{lang}__"
    out_dir = Path(args.out or f"./onnx_models/{lang}").resolve()
    test_words = args.test_words or DEFAULT_TEST_WORDS

    # -- 1. load --
    print(f"[1/5] Loading IndicXlit for '{lang}'...")
    from ai4bharat.transliteration import XlitEngine

    engine = XlitEngine(lang, beam_width=1, rescore=False, src_script_type="en")
    task = engine.transliterator.task
    src_dict = task.source_dictionary
    tgt_dict = task.target_dictionary
    model = engine.transliterator.models[0]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lang_tok_idx = src_dict.index(lang_tok)
    if lang_tok_idx == src_dict.unk():
        sys.exit(f"FATAL: {lang_tok} is not in the source dictionary.")

    pad_idx, eos_idx = src_dict.pad(), src_dict.eos()
    print(f"      src vocab {len(src_dict)}, tgt vocab {len(tgt_dict)}, "
          f"{lang_tok} -> {lang_tok_idx}")

    # -- 2. torch sanity --
    patch_future_mask()
    encoder_w = EncoderWrapper(model.encoder, pad_idx, eos_idx).eval()
    decoder_w = DecoderWrapper(model.decoder).eval()

    def encode(word):
        return [lang_tok_idx] + [src_dict.index(c) for c in word.lower()] + [eos_idx]

    def detok(ids):
        toks = [tgt_dict[i] for i in ids]
        return "".join(t for t in toks
                       if not (t.startswith("<") and t.endswith(">"))
                       and not (t.startswith("__") and t.endswith("__")))

    @torch.no_grad()
    def torch_greedy(word):
        src = torch.tensor([encode(word)], dtype=torch.long)
        enc_out, enc_mask = encoder_w(src)
        tokens = torch.tensor([[tgt_dict.eos()]], dtype=torch.long)
        emitted = []
        for _ in range(args.max_len):
            logits = decoder_w(tokens, enc_out, enc_mask)[0].clone()
            logits[tgt_dict.pad()] = -float("inf")
            logits[tgt_dict.unk()] = -float("inf")
            nxt = int(logits.argmax().item())
            if nxt == tgt_dict.eos():
                break
            emitted.append(nxt)
            tokens = torch.cat([tokens, torch.tensor([[nxt]])], dim=1)
        return detok(emitted)

    print("\n[2/5] PyTorch sanity check...")
    ok_all = True
    for w in test_words:
        got = torch_greedy(w)
        ref = engine.translit_word(w, topk=1)[lang][0]
        ok = got == ref
        ok_all &= ok
        print(f"      {'OK  ' if ok else 'DIFF'} {w:14s} torch={got!r:22s} ref={ref!r}")
    if not ok_all:
        sys.exit("\nPyTorch sanity FAILED - wrappers do not match reference engine.")
    print("      all match")

    # -- 3. export --
    print("\n[3/5] Exporting ONNX...")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    letters = [src_dict.index(c) for c in "abcdefgh"]
    dummy_src = torch.tensor([[lang_tok_idx] + letters + [eos_idx]], dtype=torch.long)
    with torch.no_grad():
        dummy_enc_out, dummy_enc_mask = encoder_w(dummy_src)
    dummy_prev = torch.tensor([[tgt_dict.eos()] + [5, 6, 7, 8]], dtype=torch.long)

    enc_fp32 = out_dir / "encoder.fp32.onnx"
    torch.onnx.export(
        encoder_w, (dummy_src,), str(enc_fp32),
        export_params=True, opset_version=args.opset, do_constant_folding=True,
        dynamo=False,
        input_names=["src_tokens"],
        output_names=["encoder_out", "encoder_padding_mask"],
        dynamic_axes={
            "src_tokens":           {0: "batch", 1: "src_len"},
            "encoder_out":          {0: "src_len", 1: "batch"},
            "encoder_padding_mask": {0: "batch", 1: "src_len"},
        },
    )
    print(f"      {enc_fp32.name}  {enc_fp32.stat().st_size/1e6:.2f} MB")

    dec_fp32 = out_dir / "decoder.fp32.onnx"
    torch.onnx.export(
        decoder_w, (dummy_prev, dummy_enc_out, dummy_enc_mask), str(dec_fp32),
        export_params=True, opset_version=args.opset, do_constant_folding=True,
        dynamo=False,
        input_names=["prev_output_tokens", "encoder_out", "encoder_padding_mask"],
        output_names=["logits"],
        dynamic_axes={
            "prev_output_tokens":   {0: "batch", 1: "tgt_len"},
            "encoder_out":          {0: "src_len", 1: "batch"},
            "encoder_padding_mask": {0: "batch", 1: "src_len"},
            "logits":               {0: "batch"},
        },
    )
    print(f"      {dec_fp32.name}  {dec_fp32.stat().st_size/1e6:.2f} MB")

    if args.no_quantize:
        enc_path, dec_path = enc_fp32, dec_fp32
    else:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        enc_path = out_dir / "encoder.int8.onnx"
        dec_path = out_dir / "decoder.int8.onnx"
        print("      Quantizing encoder to INT8...")
        quantize_dynamic(str(enc_fp32), str(enc_path),
                         weight_type=QuantType.QUInt8, per_channel=False)
        print("      Quantizing decoder to INT8...")
        quantize_dynamic(str(dec_fp32), str(dec_path),
                         weight_type=QuantType.QUInt8, per_channel=False)
        print(f"      {enc_path.name}  {enc_path.stat().st_size/1e6:.2f} MB")
        print(f"      {dec_path.name}  {dec_path.stat().st_size/1e6:.2f} MB")
        if not args.keep_fp32:
            enc_fp32.unlink()
            dec_fp32.unlink()

    # -- 4. sidecar files --
    print("\n[4/5] Writing vocab and config...")
    with open(out_dir / "src_vocab.json", "w", encoding="utf-8") as f:
        json.dump([src_dict[i] for i in range(len(src_dict))], f, ensure_ascii=False)
    with open(out_dir / "tgt_vocab.json", "w", encoding="utf-8") as f:
        json.dump([tgt_dict[i] for i in range(len(tgt_dict))], f, ensure_ascii=False)

    config = {
        "lang": lang,
        "lang_token": lang_tok,
        "src_lang_token_idx": lang_tok_idx,
        "src_eos_idx": eos_idx,
        "src_pad_idx": pad_idx,
        "tgt_eos_idx": tgt_dict.eos(),
        "tgt_pad_idx": tgt_dict.pad(),
        "tgt_unk_idx": tgt_dict.unk(),
        "tgt_bos_idx": tgt_dict.bos(),
        "decoder_start_token_idx": tgt_dict.eos(),
        "opset": args.opset,
        "quantized": not args.no_quantize,
    }
    with open(out_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # -- 5. onnx sanity --
    print("\n[5/5] ONNX sanity check...")
    import numpy as np
    import onnxruntime as ort

    enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    def onnx_greedy(word):
        src = np.array([encode(word)], dtype=np.int64)
        enc_out, enc_mask = enc_sess.run(None, {"src_tokens": src})
        EOS, PAD, UNK = tgt_dict.eos(), tgt_dict.pad(), tgt_dict.unk()
        prev = np.array([[EOS]], dtype=np.int64)
        emitted = []
        for _ in range(args.max_len):
            logits, = dec_sess.run(None, {
                "prev_output_tokens": prev,
                "encoder_out": enc_out,
                "encoder_padding_mask": enc_mask,
            })
            logits = logits[0].copy()
            logits[PAD] = -np.inf
            logits[UNK] = -np.inf
            nxt = int(logits.argmax())
            if nxt == EOS:
                break
            emitted.append(nxt)
            prev = np.concatenate([prev, [[nxt]]], axis=1)
        return detok(emitted)

    diffs = 0
    for w in test_words:
        got = onnx_greedy(w)
        ref = engine.translit_word(w, topk=1)[lang][0]
        ok = got == ref
        diffs += 0 if ok else 1
        print(f"      {'OK  ' if ok else 'DIFF'} {w:14s} onnx={got!r:22s} ref={ref!r}")

    print("\n" + "=" * 62)
    if diffs == 0:
        print(f"SUCCESS: ONNX model exported to {out_dir}")
    else:
        print(f"CONVERSION HAS {diffs} DIFF(S)")
    print("=" * 62)
    return 0 if diffs == 0 else 2


if __name__ == "__main__":
    sys.exit(main())

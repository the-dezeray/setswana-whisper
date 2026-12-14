
# Kaggle tsn teacher audit
# Frozen teacher audit: dsfsi turbo-tsn on NCHLT test + the 300-clip ANV anchor.
# No training. Establishes whether distillation has anything to transfer.

import os, sys, json, time, io, re, unicodedata, subprocess, hashlib, random, gc, shutil
import numpy as np
from math import gcd

DATASET_TAG = "teacher-audit"
DATASET = "dsfsi-anv/za-african-next-voices"
DATASET_REV = "9e95988ca3349524dfdf6c16a5b94a085001f591"
LANG = "tsn"
PLACEHOLDER_LANG = "swahili"
WORK = "/kaggle/working"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
NCHLT = "danielshaps/nchlt_speech_tsn"
NCHLT_REV = "3d186f09f2e7c3fc433ab5deb2e9e20412830074"
TEACHER = "dsfsi-anv/whisper-large-v3-turbo-anv-tsn"

N_DEV = 300
DEV_BUFFER = 500
DEV_FP = "1be8cd6ef00869d6"

os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "datasets[audio]==3.6.0", "transformers==4.52.4",
                "jiwer", "soundfile", "scipy", "accelerate"], check=False)

import soundfile as sf
import torch
import jiwer
from datasets import load_dataset, Audio
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer
from scipy.signal import resample_poly

CHECK_TOK = WhisperTokenizer.from_pretrained("openai/whisper-small",
                                             language=PLACEHOLDER_LANG, task="transcribe")


def norm(t):
    t = unicodedata.normalize("NFD", str(t))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"[^\w\s'-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def keep(duration, transcript):
    if not transcript or not str(transcript).strip():
        return False
    if not (1.5 <= duration <= 20):
        return False
    return 4 <= len(norm(transcript)) / duration <= 30


def load_16k(audio):
    # load_dataset decodes Audio by default, so the common case is an "array";
    # ANV is cast to decode=False and arrives as raw "bytes".
    if audio.get("array") is not None:
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate") or 16000)
    elif audio.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g)
    return wav.astype(np.float32)


def i16(wav):
    return np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)


def sha_texts(clips):
    return hashlib.sha256("\n".join(c["text"] for c in clips).encode("utf-8")).hexdigest()[:16]


def build_anv(split, n, buf, label):
    i16p = os.path.join(WORK, f"{label}.i16")
    ds = load_dataset(DATASET, LANG, split=split, streaming=True, revision=DATASET_REV)
    ds = ds.filter(keep, input_columns=["duration", "transcript"])
    ds = ds.shuffle(seed=42, buffer_size=buf)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, speakers, off, t0 = [], set(), 0, time.time()
    with open(i16p, "wb") as f:
        for ex in ds:
            text = norm(ex["transcript"])
            if not text or len(CHECK_TOK(text).input_ids) > 440:
                continue
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": ex.get("recorder_uuid"), "type": ex.get("type")})
            off += len(a)
            speakers.add(ex.get("recorder_uuid"))
            if len(clips) >= n:
                break
    print(f"{label}: {len(clips)} clips, {off/16000/3600:.2f} h, {len(speakers)} speakers, "
          f"fp {sha_texts(clips)}", flush=True)
    return {"clips": clips, "i16": i16p, "hours": off/16000/3600,
            "speakers": len(speakers), "fingerprint": sha_texts(clips)}


def build_nchlt():
    i16p = os.path.join(WORK, "nchlt_test.i16")
    ds = load_dataset(NCHLT, split="test", revision=NCHLT_REV)
    # datasets decodes Audio through librosa, which is not always installed; keep raw
    # bytes and let soundfile handle the decode so this cannot fail silently.
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, off, t0 = [], 0, time.time()
    fails = 0
    with open(i16p, "wb") as f:
        for ex in ds:
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                fails += 1
                continue
            text = norm(ex["text"])
            if not text:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": str(ex.get("speaker_id")), "type": "nchlt"})
            off += len(a)
    if not clips:
        raise SystemExit(f"nchlt build produced 0 clips ({fails} decode failures)")
    print(f"nchlt test: {len(clips)} clips, {off/16000/3600:.2f} h, "
          f"{len({c['speaker'] for c in clips})} speakers, {fails} failed "
          f"({time.time()-t0:.0f}s)", flush=True)
    return {"clips": clips, "i16": i16p, "hours": off/16000/3600}


def load_split(meta):
    raw = np.memmap(meta["i16"], dtype=np.int16, mode="r")
    return [{"array": raw[c["offset"]:c["offset"] + c["length"]], "text": c["text"],
             "speaker": c["speaker"]} for c in meta["clips"]]


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


def bootstrap_ci(refs, hyps, groups=None, n=1000, seed=0):
    rng = random.Random(seed)
    N = len(refs)
    vals = []
    if groups is None:
        for _ in range(n):
            idx = [rng.randrange(N) for _ in range(N)]
            try:
                vals.append(jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx]))
            except Exception:
                pass
    else:
        uniq = sorted(set(groups))
        buckets = {g: [i for i in range(N) if groups[i] == g] for g in uniq}
        for _ in range(n):
            pick = [rng.choice(uniq) for _ in uniq]
            idx = [i for g in pick for i in buckets[g]]
            try:
                vals.append(jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx]))
            except Exception:
                pass
    if not vals:
        return None
    vals.sort()
    return [round(100 * vals[int(0.025 * len(vals))], 2),
            round(100 * vals[int(0.975 * len(vals))], 2)]


@torch.no_grad()
def generate_eval(model, items, fe, tok, beams=1, language=None, bs=8, show=0, tag=""):
    model.eval()
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = language
    hyps, refs = [], []
    t0 = time.time()
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        enc = fe([as_float(b["array"]) for b in batch], sampling_rate=16000,
                 return_tensors="pt", return_attention_mask=True)
        f = enc.input_features.to(model.device, dtype=model.dtype)
        attn = enc.get("attention_mask")
        attn = (torch.ones(f.shape[:2], dtype=torch.long, device=model.device)
                if attn is None else attn.to(model.device))
        kw = dict(max_new_tokens=200, attention_mask=attn)
        if beams > 1:
            kw.update(num_beams=beams, no_repeat_ngram_size=3)
        ids = model.generate(f, **kw)
        hyps += [norm(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        refs += [b["text"] for b in batch]
    wer = 100 * jiwer.wer(refs, hyps)
    cer = 100 * jiwer.cer(refs, hyps)
    groups = [b.get("speaker") for b in items]
    ci = bootstrap_ci(refs, hyps, groups if len(set(groups)) > 1 else None)
    print(f"{tag}: WER {wer:.2f} CER {cer:.2f} CI {ci} ({len(refs)} clips, "
          f"{time.time()-t0:.0f}s)", flush=True)
    for r, h in list(zip(refs, hyps))[:show]:
        print("REF:", r, flush=True)
        print("HYP:", h, flush=True)
    return {"wer": round(wer, 2), "cer": round(cer, 2), "ci95": ci, "n": len(refs),
            "beams": beams, "language": language,
            "utt": [{"ref": r, "hyp": h, "speaker": g}
                    for r, h, g in zip(refs, hyps, groups)]}


def main():
    t0 = time.time()
    anchor = build_anv("dev", N_DEV, DEV_BUFFER, "anchor")
    if anchor["fingerprint"] != DEV_FP:
        raise SystemExit(f"ANCHOR MISMATCH {anchor['fingerprint']} != {DEV_FP}")
    nchlt = build_nchlt()

    print("loading teacher processor", flush=True)
    try:
        processor = WhisperProcessor.from_pretrained(
            TEACHER, language=PLACEHOLDER_LANG, task="transcribe")
    except Exception as e:
        print(f"teacher processor missing ({e}); using base repo", flush=True)
        processor = WhisperProcessor.from_pretrained(
            "openai/whisper-large-v3-turbo", language=PLACEHOLDER_LANG,
            task="transcribe")
    fe, tok = processor.feature_extractor, processor.tokenizer
    print("loading teacher", flush=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        TEACHER, torch_dtype=torch.float16).to("cuda")
    print(f"teacher loaded: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params",
          flush=True)

    a_items = load_split(anchor)
    n_items = load_split(nchlt)
    out = {"dataset": DATASET_TAG, "teacher": TEACHER,
           "anchor_n": len(a_items), "anchor_hours": round(anchor["hours"], 2),
           "anchor_speakers": anchor["speakers"], "anchor_fp": anchor["fingerprint"],
           "nchlt_n": len(n_items), "nchlt_hours": round(nchlt["hours"], 2),
           "evals": {}}

    out["evals"]["anchor_greedy_auto"] = generate_eval(
        model, a_items, fe, tok, beams=1, language=None, show=3, tag="anchor greedy auto")
    out["evals"]["anchor_greedy_placeholder"] = generate_eval(
        model, a_items, fe, tok, beams=1, language=PLACEHOLDER_LANG, show=0,
        tag="anchor greedy placeholder")
    out["evals"]["nchlt_greedy_auto"] = generate_eval(
        model, n_items, fe, tok, beams=1, language=None, show=3, tag="nchlt greedy auto")
    out["wall_hours"] = round((time.time() - t0) / 3600, 2)

    for k, v in out["evals"].items():
        json.dump(v.pop("utt"), open(os.path.join(WORK, f"utt_teacher_{k}.json"), "w"))
    json.dump(out, open(os.path.join(WORK, "teacher_results.json"), "w"), indent=2)
    print("wrote teacher_results.json", flush=True)


main()

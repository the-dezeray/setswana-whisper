# Evaluate dsfsi-anv/whisper-large-v3-turbo-anv-tsn on the cached dev split,
# using the same normalisation and metrics as our fine-tuning runs.
#
# Model card reference: WER 16.88 on their eval set (best validation 10.15 at step 800).
# That is the number our fine-tune has to beat.
#
# Prereqs: run 01_cache_dataset.py first (needs $CACHE_DIR/dev.i16 + dev.json).

import os, json, time
import numpy as np
import torch
import jiwer
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

CACHE_DIR = "/content/drive/MyDrive/tsn-cache"
MODEL = "dsfsi-anv/whisper-large-v3-turbo-anv-tsn"
PLACEHOLDER_LANG = "swahili"   # only used for the second pass; first pass lets the model decide

assert "norm" in globals() or True


def load_split(split):
    meta = json.load(open(os.path.join(CACHE_DIR, f"{split}.json")))
    raw = np.memmap(os.path.join(CACHE_DIR, f"{split}.i16"), dtype=np.int16, mode="r")
    out = []
    for c in meta["clips"]:
        out.append({"array": raw[c["offset"]:c["offset"] + c["length"]], "text": c["text"]})
    return out


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


dev = load_split("dev")
print(f"dev: {len(dev)} clips", flush=True)

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
model.eval()
model.generation_config.forced_decoder_ids = None

fe, tok = processor.feature_extractor, processor.tokenizer


@torch.no_grad()
def run(items, beams=5, language=None, bs=8, show=4):
    if language:
        model.generation_config.language = language
    model.generation_config.task = "transcribe"
    hyps, refs = [], []
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        enc = fe([as_float(b["array"]) for b in batch], sampling_rate=16000,
                 return_tensors="pt", return_attention_mask=True)
        feats = enc.input_features.to(model.device)
        attn = enc.get("attention_mask")
        attn = (torch.ones(feats.shape[:2], dtype=torch.long, device=model.device)
                if attn is None else attn.to(model.device))
        kw = dict(max_new_tokens=200, attention_mask=attn)
        if beams > 1:
            kw.update(num_beams=beams, no_repeat_ngram_size=3)
        ids = model.generate(feats, **kw)
        hyps += [norm(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        refs += [b["text"] for b in batch]
    wer, cer = 100 * jiwer.wer(refs, hyps), 100 * jiwer.cer(refs, hyps)
    tag = f"lang={language or 'auto'} beams={beams}"
    print(f"{tag}: WER {wer:.1f}   CER {cer:.1f}   ({len(refs)} clips)", flush=True)
    for r, h in list(zip(refs, hyps))[:show]:
        print("REF:", r)
        print("HYP:", h)
        print()
    return {"wer": wer, "cer": cer}


t0 = time.time()
results = {
    "auto_beams1": run(dev, beams=1, language=None),
    "auto_beams5": run(dev, beams=5, language=None),
    "placeholder_beams5": run(dev, beams=5, language=PLACEHOLDER_LANG),
}
print(f"total {time.time()-t0:.0f}s")
print(json.dumps(results, indent=2))

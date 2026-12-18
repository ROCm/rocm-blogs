#!/usr/bin/env python3
"""Build fixed-length real-text prompts (JSONL, `prompt` column) for `vllm bench serve --dataset-name custom`.

Each prompt packs whole ShareGPT conversations (disjoint within a file) and is trimmed to the target
token count minus CHAT_TEMPLATE_RESERVE, since the bench applies the chat template on top.
Usage: build_text_prompts.py <sharegpt.json> <tokenizer_dir> <out_dir> <isl>:<count> [<isl>:<count> ...]
"""
import json
import random
import sys

from tokenizers import Tokenizer

HEADER = "Read the following conversations carefully, then write a detailed analysis of them.\n\n"
CHAT_TEMPLATE_RESERVE = 16

src, tok_dir, out_dir, *specs = sys.argv[1:]
_tok = Tokenizer.from_file(f"{tok_dir}/tokenizer.json")


class _Ids:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def tok(text, add_special_tokens=False):
    if isinstance(text, list):
        return _Ids([e.ids for e in _tok.encode_batch(text, add_special_tokens=add_special_tokens)])
    return _Ids(_tok.encode(text, add_special_tokens=add_special_tokens).ids)


tok.decode = _tok.decode
convs = []
for c in json.load(open(src)):
    turns = [t.get("value", "").strip() for t in c.get("conversations", [])]
    text = "\n\n".join(t for t in turns if t)
    if len(text) > 200:
        convs.append(text)
random.Random(0).shuffle(convs)
ids = tok(convs, add_special_tokens=False).input_ids
head = tok(HEADER, add_special_tokens=False).input_ids
print(f"conversations={len(convs)} tokens={sum(map(len, ids))}", flush=True)

for spec in specs:
    isl, count = map(int, spec.split(":"))
    target = isl - CHAT_TEMPLATE_RESERVE
    out, lens, i = [], [], 0
    for _ in range(count):
        buf = list(head)
        while len(buf) < target:
            if i == len(ids):
                sys.exit(f"corpus exhausted at isl={isl} after {len(out)} prompts")
            buf += ids[i] + tok("\n\n---\n\n", add_special_tokens=False).input_ids
            i += 1
        text = tok.decode(buf[:target])
        out.append(text)
        lens.append(len(tok(text, add_special_tokens=False).input_ids))
    path = f"{out_dir}/sharegpt_isl{isl}_n{count}.jsonl"
    with open(path, "w") as f:
        for t in out:
            f.write(json.dumps({"prompt": t}) + "\n")
    print(f"{path}: prompts={count} body_tokens min={min(lens)} max={max(lens)} conversations_used={i}", flush=True)

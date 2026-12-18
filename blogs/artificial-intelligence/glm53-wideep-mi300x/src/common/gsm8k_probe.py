#!/usr/bin/env python3
# Tiny gsm8k-style correctness probe used by correctness_gate.sh.
# A "bad routing path serves fast but wrong" — so we check that greedy answers to
# simple grade-school math word problems are actually correct. Requires >= PASS_MIN
# correct out of the set, else the gate FAILS (routing/EP combine likely wrong).
import json, os, re, sys, urllib.request

URL   = os.environ.get("GATE_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ["GATE_MODEL"]
PASS_MIN = int(os.environ.get("GSM8K_PASS_MIN", "6"))

# (question, integer answer)
QA = [
    ("Natalia sold clips to 48 friends in April, and then she sold half as many clips in May. "
     "How many clips did she sell altogether in April and May? Give only the final integer.", 72),
    ("Weng earns $12 an hour for babysitting. Yesterday she babysat for 50 minutes. "
     "How many dollars did she earn? Give only the final integer.", 10),
    ("Betty has half of the $100 she needs for a wallet. Her parents give her $15 and her "
     "grandparents give her twice as much as her parents. How many more dollars does Betty "
     "need? Give only the final integer.", 5),
    ("James writes a 3-page letter to 2 different friends twice a week. How many pages does he "
     "write a year? Give only the final integer.", 624),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total "
     "does it take? Give only the final integer.", 3),
    ("A classroom has 15 boys and 10 girls. If 5 more girls join, how many students are there in "
     "total? Give only the final integer.", 30),
    ("Mark has 4 boxes with 6 pencils each. He gives away 7 pencils. How many pencils does he "
     "have left? Give only the final integer.", 17),
    ("A train travels 60 miles per hour for 3 hours, then 40 miles in 1 hour. How many miles did "
     "it travel in total? Give only the final integer.", 220),
]

def ask(q):
    # Without a reasoning parser the </think> marker is a special token and is stripped,
    # gluing the final answer onto the last reasoning number ("= 72" + "72" -> "7272").
    # Keep special tokens so the answer can be read from after </think>.
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "user", "content": q}],
                       "max_tokens": 2048, "temperature": 0,
                       "skip_special_tokens": False}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    content = m.get("content") or ""
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    if "</think>" in content:
        return content.split("</think>")[-1]
    return content if content.strip() else reasoning

def last_int(text):
    t = text.replace(",", "").strip()
    # Glued final answer ("= 72" + "72" -> "...7272"): collapse a trailing number that is an
    # exact repeat of itself. Safe for this fixed QA set (no answer is a doubled digit string).
    m = re.search(r"(?<!\d)(\d+)\1\D*$", t)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", t)
    return int(nums[-1]) if nums else None

correct = 0
for q, a in QA:
    try:
        t = ask(q)
        got = last_int(t)
        ok = (got == a)
        correct += int(ok)
        print(f"[gsm8k] expect={a} got={got} {'OK' if ok else 'WRONG'} :: {t.strip()[:160]!r}")
    except Exception as e:
        print(f"[gsm8k] ERROR expect={a}: {e}")

print(f"GSM8K_SCORE={correct}/{len(QA)} (pass_min={PASS_MIN})")
sys.exit(0 if correct >= PASS_MIN else 1)

"""VOPD-lite teacher traces: a strong teacher writes step-by-step solutions, the
exact verifier keeps the correct ones, sft.py trains on them with prefix-masked
(answer-only) loss.

Why: ProcAI RFT starved (GSM8K pass@4 3.5%) - the student cannot generate its
own training signal. A teacher (Qwen3-4B) can; the verifier keeps it honest.

  .venv/bin/python scripts/make_teacher_traces.py --n 150 --out data/teacher_v1.jsonl --backend ollama
  OPENCODE_API_KEY=oc_sk_... .venv/bin/python scripts/make_teacher_traces.py --n 150 --out data/teacher_v1.jsonl --backend api  # frontier teacher, ~$0.0001/prompt
  .venv/bin/python scripts/make_teacher_traces.py --n 50 --out /tmp/t.jsonl --backend mock --gsm_frac 0  # tests: no model, no network

Output: jsonl of {"text": prompt+trace, "prefix": prompt, "pass_rate": c/k}.
Prompt versions: v1 (short instruction suffix) vs v2 (full teacher system
prompt + 1-shot example below). Same verifier either way, so A/B-ing the
versions measures trace pedagogy, not filtering.
"""

SYSTEM_V2 = """You solve problems the way a careful student shows work on paper: short numbered steps, plain words, then a check.

Rules:
1. Number every step: 1. 2. 3. ... One small computation per step.
2. Use only plain ASCII words a child would know, and plain digits. No emojis, bold, headers, or bullets.
3. Never hedge: do not write maybe, probably, I think, seems, might, or sorry.
4. No introductions and no conclusions. Start directly with step 1.
5. The second-to-last step is always a CHECK: redo the key computation a different way and confirm it matches.
6. The last line is exactly: #### <number> - nothing else on that line.
7. Only write numbers you computed. Never guess, never invent facts.

Example:
What is 46 + 79? Answer:
1. Add ones: 6 + 9 = 15. Write 5, carry 1.
2. Add tens: 4 + 7 + 1 = 12.
3. Check: 125 - 79 = 46, matches.
#### 125"""


def v2_prompt(question):
    return SYSTEM_V2 + "\n\nProblem: " + question.strip() + "\nAnswer:\n"


def v1_prompt(question, kind):
    if kind == "gsm8k":
        return question + "\nSolve in at most 6 short steps, then write the final answer as #### <number> and stop.\nAnswer: "
    return question + " Solve in at most 6 short steps, then write the final answer as #### <number> and stop. "
import argparse
import json
import os
import random
import re
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import make_synth as ms  # noqa: E402

ms.MODE = "train"  # NEVER the held-out slice: same discipline as make_synth.py


def gold_answer(a):  # GSM8K #### verifier, same as rft.py
    mm = re.search(r"####\s*(-?[\d,.]+)", a)
    return mm.group(1).replace(",", "").strip() if mm else None


def last_number_ok(trace, want):  # fallback if no #### marker: CoT traces end with the answer
    ms = re.findall(r"\d+", trace)
    return bool(ms) and ms[-1] == want


def check_trace(trace, want):  # #### marker wins; else the last number written
    g = gold_answer(trace)
    if g is not None:
        return g == want
    return last_number_ok(trace, want)


class Teacher:
    def sample(self, prompt, k, n, temp):
        raise NotImplementedError  # -> list of k continuations


class OllamaTeacher(Teacher):  # needs `ollama serve` + `ollama pull qwen3:4b`
    def __init__(self, model="qwen3:4b", host="http://localhost:11434"):
        self.model, self.host = model, host

    def sample(self, prompt, k, n, temp):
        import urllib.request
        out = []
        for _ in range(k):
            req = urllib.request.Request(
                self.host + "/api/generate",
                data=json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                                 "options": {"temperature": temp, "num_predict": n}}).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    out.append(json.loads(r.read())["response"])
            except Exception as e:
                raise RuntimeError(f"ollama {self.model} @ {self.host} failed: {str(e)[:200]} "
                                   f"(is `ollama serve` up? did you `ollama pull {self.model}`?)")
        return out


class HFTeacher(Teacher):  # transformers-local; bf16 wants ~10GB, quantize for 8GB cards
    def __init__(self, model="Qwen/Qwen3-4B"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.mdl = AutoModelForCausalLM.from_pretrained(model, dtype="auto", device_map="auto")
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id

    def sample(self, prompt, k, n, temp):
        import torch
        inp = self.tok(prompt, return_tensors="pt").to(self.mdl.device)
        with torch.no_grad():
            gen = self.mdl.generate(**inp, do_sample=True, temperature=temp,
                                    max_new_tokens=n, num_return_sequences=k,
                                    pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(g[inp.input_ids.shape[1]:], skip_special_tokens=True) for g in gen]


class OpenCodeTeacher(Teacher):  # frontier API teacher; needs OPENCODE_API_KEY env
    def __init__(self, model="muse-spark-1.3-contributor",
                 base="https://opencode.ai/inference/go/openai/v1", effort=None):
        key = os.environ.get("OPENCODE_API_KEY")
        if not key:
            raise SystemExit("OPENCODE_API_KEY env var not set (export it; never commit it)")
        self.key, self.model, self.base, self.effort = key, model, base, effort
        self.session = os.environ.get("OPENCODE_SESSION_ID", "")

    def sample(self, prompt, k, n, temp):
        import urllib.request
        out = []
        for _ in range(k):
            body = {"model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": n, "temperature": temp}
            if self.effort:  # None = server default; "max" spends ~600 reasoning tokens (overkill here)
                body["reasoning_effort"] = self.effort
            req = urllib.request.Request(
                self.base + "/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + self.key,
                         "x-opencode-session": self.session,
                         # Cloudflare 1010 blocks bare-urllib clients: look like a browser
                         "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    d = json.loads(r.read())
                out.append(d["choices"][0]["message"]["content"] or "")
            except Exception as e:
                raise RuntimeError(f"opencode API {self.model} failed: {str(e)[:200]}")
        return out


class MockTeacher(Teacher):  # deterministic, tests only: pass_rate cycles 1.0/.5/.25/0 by prompt hash
    def __init__(self, answer_fn):
        self.answer_fn = answer_fn

    def sample(self, prompt, k, n, temp):
        want = self.answer_fn(prompt)
        wrong = str(int(want) + 1) if want and want.isdigit() else "wrong"
        r = zlib.crc32(prompt.encode()) % 4
        out = []
        for j in range(k):
            ok = True if r == 0 else (j % 2 == 0) if r == 1 else (j == 0) if r == 2 else False
            v = want if ok else wrong
            out.append(f"Working through it step by step, the result is {v}. #### {v}")
        return out


def build_prompts(n, gsm_frac, seed, version="v2"):
    rng = random.Random(seed)
    n_gsm, recs = int(n * gsm_frac), []
    for _ in range(n - n_gsm):  # synth: multi-step + word arithmetic, MODE=train
        p, a = (ms.gen_multi if rng.random() < 0.5 else ms.gen_arith2)(rng)
        recs.append((p, a, "synth"))
    if n_gsm:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        idx = rng.sample(range(len(ds)), min(n_gsm, len(ds)))
        for i in idx:
            q, want = ds[i]["question"].strip(), gold_answer(ds[i]["answer"])
            if want is not None:
                recs.append((q, want, "gsm8k"))
    out = []
    for p, a, kind in recs:
        out.append((v2_prompt(p) if version == "v2" else v1_prompt(p, kind), a, kind))
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--backend", choices=["ollama", "hf", "mock", "api"], default="ollama")
    ap.add_argument("--model", default=None, help="override backend default (qwen3:4b / Qwen/Qwen3-4B / muse-spark-1.3-contributor)")
    ap.add_argument("--effort", default="low", help="API backend only: reasoning effort (low fits easy items; max burns budget on hidden reasoning)")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--gsm_frac", type=float, default=0.5, help="fraction of prompts from GSM8K-train (0 = synth only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt_version", choices=["v1", "v2"], default="v2")
    args = ap.parse_args()
    recs = build_prompts(args.n, args.gsm_frac, args.seed, args.prompt_version)
    answers = {p: w for p, w, _ in recs}
    teacher = {"ollama": OllamaTeacher, "hf": HFTeacher, "mock": MockTeacher,
                 "api": OpenCodeTeacher}[args.backend]
    if args.backend == "mock":
        teacher = MockTeacher(answers.get)
    else:
        kw = ({"model": args.model} if args.model else {})
        if args.backend == "api" and args.effort:
            kw["effort"] = args.effort
        teacher = teacher(**kw)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    kept, tot_c, tot_k = 0, 0, 0
    with open(args.out, "w") as f:
        for i, (prompt, want, kind) in enumerate(recs):
            try:
                conts = teacher.sample(prompt, k=args.k, n=args.max_tokens, temp=args.temp)
            except RuntimeError as e:
                print(f"prompt {i} skipped ({e})", flush=True)
                continue
            good = [c for c in conts if check_trace(c, want)]
            tot_c += len(good)
            tot_k += len(conts)
            if good:  # first correct wins, as in rft.py
                f.write(json.dumps({"text": prompt + good[0], "prefix": prompt,
                                    "pass_rate": len(good) / len(conts), "source": kind}) + "\n")
                kept += 1
            if (i + 1) % 25 == 0:
                print(f"gen {i+1}/{len(recs)} kept={kept} pass@1={tot_c/max(1,tot_k):.2f}", flush=True)
    print(f"kept {kept}/{len(recs)} first-correct traces -> {args.out} (pass@1 {tot_c/max(1,tot_k):.2f})")


if __name__ == "__main__":
    main()

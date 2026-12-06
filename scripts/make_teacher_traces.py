"""VOPD-lite teacher traces: a strong teacher writes step-by-step solutions, the
exact verifier keeps the correct ones, sft.py trains on them with prefix-masked
(answer-only) loss.

Why: ProcAI RFT starved (GSM8K pass@4 3.5%) - the student cannot generate its
own training signal. A teacher (Qwen3-4B) can; the verifier keeps it honest.

  .venv/bin/python scripts/make_teacher_traces.py --n 150 --out data/teacher_v1.jsonl --backend ollama
  OPENCODE_API_KEY=$OPENCODE_API_KEY .venv/bin/python scripts/make_teacher_traces.py --n 150 --out data/teacher_v1.jsonl --backend api  # frontier teacher, ~$0.0001/prompt
  .venv/bin/python scripts/make_teacher_traces.py --n 50 --out /tmp/t.jsonl --backend mock --gsm_frac 0  # tests: no model, no network

Output: jsonl of {"text": prompt+trace, "prefix": prompt, "pass_rate": c/k}.
Prompt versions: v1 (short instruction suffix), v2 (7 rules + check + 1-shot),
v3 (compact LEDGER + strict gates), v4 (virtue traces: hard/soft gate split,
normalizer, proof-shaped + abstention). Same verifier within a version, so A/B
across versions measures pedagogy + coverage, not filtering luck.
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


SYSTEM_V3 = """Show work in exactly this shape. Nothing before GIVEN, nothing after ####.

GIVEN: <each fact as name = number unit, separated by ; >
WANT: <unknown name (unit)>
FIRST: <order: story order / times before plus / brackets first>
1. <what>: <a> <op> <b> = <c> [unit]
(more numbered steps, max 6, one = each)
<k>. Check: <recompute the answer a different way> = <n> matches
#### <number>

Rules: plain words, no hedging, CHECK must recompute differently (never restate), #### line has digits only.

Example:
Problem: Mia has 4 apples. She buys 2 bags with 6 apples each. How many apples now?
Answer with steps:
GIVEN: start = 4 apples; bags = 2; per bag = 6 apples
WANT: now (apples)
FIRST: times before plus
1. Bag apples: 2 * 6 = 12 apples.
2. Total: 4 + 12 = 16 apples.
3. Check: 6 + 6 + 4 = 16 matches total.
#### 16"""


def v3_prompt(question):
    return SYSTEM_V3 + "\n\nProblem: " + question.strip() + "\nAnswer with steps:\n"


SYSTEM_V4 = """Show work in exactly this shape. Nothing before GIVEN, nothing after ####.

GIVEN: <each fact as name = number unit, separated by ; >
WANT: <unknown name (unit)>
1. <what>, because <which fact>: <a> <op> <b> = <c> [unit]. Not <wrong idea>, because <why not>.
(more steps, max 8; every step says because; combine TWO numbers at a time, never three)
<k>. Check: <recompute a found number a different way, two numbers at a time> = <n> matches
#### <number>

Answer from the facts. If a fact you need is missing, say so. Answer only if the facts suffice:
GIVEN: <facts you have>
WANT: <unknown>
MISSING: <the one fact you need>
#### CANNOT TELL: <fact-name>

Plain words, short sentences, like explaining to a friend. Digits only in ####.

Example (solved):
Problem: Mia has 4 apples. She buys 2 bags with 6 apples each. How many apples now?
Answer with steps:
GIVEN: start = 4 apples; bags = 2; per bag = 6 apples
WANT: now (apples)
1. Bag apples, because bags = 2 and per bag = 6: 2 * 6 = 12 apples. Not 2 + 6, because each bag holds 6.
2. Total, because start = 4 and bag apples = 12: 4 + 12 = 16 apples.
3. Check: 16 - 4 = 12 matches bag apples.
#### 16

Example (missing fact):
Problem: Mia has 4 apples. She buys some bags with 6 apples each. How many apples now?
Answer with steps:
GIVEN: start = 4 apples; per bag = 6 apples
WANT: now (apples)
MISSING: how many bags she buys
#### CANNOT TELL: bags"""


def v4_prompt(question):
    return SYSTEM_V4 + "\n\nProblem: " + question.strip() + "\nAnswer with steps:\n"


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


def gold_answer(a):  # LAST #### wins (a trace may discuss then conclude)
    mms = re.findall(r"####\s*(-?[0-9]+(?:\.[0-9]+)?)", a)
    return mms[-1] if mms else None


def norm_num(s):  # 0125 -> 125, 125.0 -> 125 (same value, one spelling)
    s = s.strip()
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    s = s.lstrip("0") or "0"
    return ("-" if neg and s != "0" else "") + s


def check_trace(trace, want):
    g = gold_answer(trace)
    if g is None:
        return False  # strict: no #### = reject (no last-number fallback: it accepts poison)
    return norm_num(g) == norm_num(want)


_BANNED_WORDS = ("maybe", "probably", "perhaps", "possibly", "likely", "i think", "i believe",
                 "seems", "appears", "might", "could", "should", "hopefully", "assuming",
                 "sorry", "apologies", "okay", "hmm", "wait", "yep", "yeah", "trick")


def format_ok(trace, version="v3"):
    """Pedagogy gate: is this trace shaped well enough to teach from?"""
    lines = [l for l in trace.strip().splitlines() if l.strip()]
    if not lines or not re.fullmatch(r"#### -?\d+(\.\d+)?", lines[-1]):
        return False
    if sum(1 for l in lines if "####" in l) != 1:
        return False
    if version == "v1":
        return True
    if not any(re.match(r"\d+\.\s+Check:", l) or l.startswith("Check:") for l in lines):
        return False
    if version == "v2":
        return lines[0].startswith("1.")
    # v3 LEDGER: GIVEN/WANT/FIRST header, ASCII, banned words, one = per step
    if not lines[0].startswith("GIVEN:"):
        return False
    try:
        trace.encode("ascii")
    except UnicodeEncodeError:
        return False
    if any(w in trace.lower() for w in _BANNED_WORDS):
        return False
    for l in lines:
        if re.match(r"\d+\.\s", l) and "Check:" not in l and l.count("=") != 1:
            return False
    return True


def _arith_eval(expr):
    """Safe arithmetic eval (no names, no calls): + - * / and parens only."""
    import ast
    import operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}

    def ev(n):
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError(f"bad node {type(n).__name__}")

    return ev(ast.parse(expr, mode="eval").body)


def _eq_parts(frag):
    """Split chained equations ('17-19=-2; -2+12=10', '2+2=4, 4+4=8'): every part
    verified separately, so a wrong second half cannot hide behind a right first."""
    return [p for p in re.split(r"[;,]", frag) if "=" in p]


def equations_ok(trace, require_found=True):
    """Every stepped equation recomputes in Python. Catches right-answer-wrong-steps.

    require_found=False (non-numeric v4 families: entail/explain/span QA): every '='
    present must verify, but zero equations is allowed - logic prose is the judge's
    job, not this gate's. Numeric families keep require_found=True: a math trace
    with no equation is numbered waffle, exactly the F5 poison."""
    found = 0
    for line in trace.strip().splitlines():
        m = re.match(r"\d+\.\s*(?:Check:\s*)?(.*)", line.strip())
        if not m:
            continue
        body = m.group(1)
        for w, op in (("times", "*"), ("plus", "+"), ("minus", "-"), ("divided by", "/")):
            body = body.replace(w, op)
        frag = body.rsplit(":", 1)[-1]  # drop "Label:" prefix, keep the equation
        parts = _eq_parts(frag)
        if not parts:
            if require_found:
                return False  # numeric: every numbered step must compute (F5 waffle)
            continue  # non-numeric: prose steps are the judge's job, not this gate's
        for part in parts:
            if part.count("=") != 1:  # malformed: one equation per part, chains use ; or ,
                return False
            mm = re.match(r"\s*(.+?)\s*=\s*(-?[\d.]+)", part)
            lhs = mm.group(1) if mm else part.split("=", 1)[0]
            if not re.search(r"\d", lhs):
                if require_found:
                    return False  # numeric: '=' without numbers is waffle, not math
                continue  # non-numeric: prose with '=' (jack = taller than...), skip
            if not mm or not re.fullmatch(r"[\d\s+\-*/.()]+", mm.group(1)):
                return False
            try:
                if abs(_arith_eval(mm.group(1)) - float(mm.group(2))) > 1e-9 * max(1.0, abs(float(mm.group(2)))):
                    return False
            except Exception:
                return False
            found += 1
    return found > 0 if require_found else True


def normalize(trace):
    """Pre-gate wash: fixable typography only; never synthesizes markers or numbers."""
    t = trace
    t = t.replace("\\times", "*").replace("\\div", "/").replace("\\cdot", "*")
    t = re.sub(r"\\boxed\{([^}]*)\}", r"\1", t)
    t = t.replace("**", "").replace("$", "")
    t = t.replace("\\(", "").replace("\\)", "")  # \(6*2.5=15\) -> 6*2.5=15
    t = t.replace("{,}", "").replace("{", "").replace("}", "")  # 50{,}000 -> 50000
    t = t.replace("\\", "")  # leftover backslashes (\$ leaves \ after $ removal)
    t = re.sub(r"(\d),(?=\d{3}\b)", r"\1", t)          # 1,200 -> 1200
    t = re.sub(r"^[#\s]*#{1,3}\s+", "#### ", t, flags=re.M)  # ### 12 -> #### 12
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


_ABS_RE = r"#### CANNOT TELL: [a-z_]+"
_NUM_RE = r"-?\d+(?:\.\d+)?"


def _nonempty_lines(trace):
    return [l for l in trace.strip().splitlines() if l.strip()]


def terminal_ok(trace, want, kind):
    """v4: last line matches the family terminal; exactly one #### in trace."""
    lines = _nonempty_lines(trace)
    if not lines or sum(1 for l in lines if "####" in l) != 1:
        return False
    last = lines[-1]
    if want.startswith("CANNOT TELL:"):
        return bool(re.fullmatch(_ABS_RE, last))
    if kind == "entail":
        return last in ("#### YES", "#### NO")
    if kind == "explain_mc":
        return last in ("#### A", "#### B")
    if kind == "qa_abs":
        return last.startswith("#### ") and len(last) > 5
    return bool(re.fullmatch(r"#### -?\d+(\.\d+)?", last))


def check_trace_v4(trace, want, kind):
    """v4: terminal value == gold (numeric norm for numbers, exact/normalized-span else)."""
    lines = _nonempty_lines(trace)
    last = lines[-1] if lines else ""
    if want.startswith("CANNOT TELL:"):
        return last == "#### " + want
    if kind in ("entail", "explain_mc"):
        return last == "#### " + want
    if kind == "qa_abs":
        return last.startswith("#### ") and last[5:].strip().lower() == want.strip().lower()
    g = gold_answer(trace)
    return g is not None and norm_num(g) == norm_num(want)


def body_steps(trace):
    """Numbered steps as (n, is_check, frag, full): label number + 'Check:' stripped,
    frag = equation part only (label text before the last ':' dropped, because
    because-clauses may contain '='), full = whole step text for prose checks."""
    out = []
    for line in trace.strip().splitlines():
        m = re.match(r"\s*(\d+)\.\s*(.*)", line)
        if not m:
            continue
        n, body = int(m.group(1)), m.group(2)
        is_check = body.startswith("Check:")
        if is_check:
            body = body[len("Check:"):]
        out.append((n, is_check, body.rsplit(":", 1)[-1], body))
    return out


def _frag_nums(frag, side):
    halves = frag.split("=", 1)
    part = halves[side] if len(halves) > side else ""
    return {norm_num(x) for x in re.findall(_NUM_RE, part)}


def check_coverage(trace):
    """CHECK reuses >=1 DERIVED number (an RHS from an earlier step)."""
    derived = set()
    for _, is_check, frag, _ in body_steps(trace):
        parts = _eq_parts(frag)
        if is_check:
            return any(_frag_nums(p, 0) & derived for p in parts)
        for p in parts:
            derived |= _frag_nums(p, 1)
    return False


def check_differs(trace):
    """CHECK expression differs (whitespace-normalized) from the answer step."""
    steps = [(c, [p for p in _eq_parts(f) if p]) for _, c, f, _ in body_steps(trace)]
    steps = [(c, ps) for c, ps in steps if ps]
    checks = [ps for c, ps in steps if c]
    bodys = [ps for c, ps in steps if not c]
    if not checks or not bodys:
        return False
    norm = lambda f: re.sub(r"\s+", "", f.split("=", 1)[0])
    return not ({norm(p) for p in checks[-1]} & {norm(p) for p in bodys[-1]})


_NUMW = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
         "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
         "twelve": "12", "dozen": "12"}


def provenance_ok(trace):
    """Every equation-LHS number is GIVEN, KNOWN, or an earlier RHS. Soft-only:
    paraphrase ('a dozen' -> 12) false-rejects, so this ranks, never rejects."""
    lines = _nonempty_lines(trace)
    giv_text = next((l for l in lines if l.startswith("GIVEN:")), "")
    known_text = next((l for l in lines if l.startswith("KNOWN:")), "")
    avail = {norm_num(x) for x in re.findall(_NUM_RE, giv_text + " " + known_text)}
    avail |= {_NUMW[w] for w in re.findall(r"[a-z]+", giv_text.lower()) if w in _NUMW}
    for _, _, frag, _ in body_steps(trace):
        for part in _eq_parts(frag):
            if not _frag_nums(part, 0) <= avail:
                return False
            avail |= _frag_nums(part, 1)
    return True


def pairwise_ok(trace):
    """Kasliwal rule: every equation combines at most TWO numbers (one binary op)."""
    for _, _, frag, _ in body_steps(trace):
        for part in _eq_parts(frag):
            if len(re.findall(_NUM_RE, part.split("=", 1)[0])) > 2:
                return False
    return True


def numbering_ok(trace):
    """Steps numbered 1..k contiguous; a CHECK (if any) is the last numbered line."""
    steps = body_steps(trace)
    ns = [n for n, _, _, _ in steps]
    if ns != list(range(1, len(ns) + 1)) or len(ns) < 2:
        return False
    if any(c for _, c, _, _ in steps) and not steps[-1][1]:
        return False
    return True


def virtue_score(trace):
    """v4 soft rank: higher = more virtuous. Returns (score, flags). Never rejects."""
    lines = _nonempty_lines(trace)
    flags = {"len": len(trace)}
    if lines and re.fullmatch(_ABS_RE, lines[-1]):  # abstention: short + names the gap
        flags["missing"] = any(l.startswith("MISSING:") for l in lines)
        s = (2.0 if flags["missing"] else 0.0) - 0.002 * len(trace)
        return round(s, 3), flags
    steps = body_steps(trace)
    fulls = [f for _, _, _, f in steps]
    flags["header"] = trace.startswith("GIVEN:") and "\nWANT:" in trace
    flags["because_frac"] = round(sum("because" in f.lower() for f in fulls) / max(1, len(fulls)), 2)
    flags["not_alt"] = any(re.search(r"\bnot\b", f.lower()) for f in fulls)
    flags["coverage"] = check_coverage(trace)
    flags["check_differs"] = check_differs(trace)
    flags["provenance"] = provenance_ok(trace)
    flags["pairwise"] = pairwise_ok(trace)
    flags["numbering"] = numbering_ok(trace)
    flags["hedge"] = any(w in trace.lower() for w in _BANNED_WORDS)
    s = ((2.0 if flags["header"] else 0.0) + 2.0 * flags["because_frac"]
         + (1.0 if flags["not_alt"] else 0.0) + (2.0 if flags["coverage"] else 0.0)
         + (1.0 if flags["check_differs"] else 0.0)
         + (2.0 if flags["provenance"] else -3.0) + (1.0 if flags["pairwise"] else -3.0)
         + (1.0 if flags["numbering"] else 0.0) - (2.0 if flags["hedge"] else 0.0)
         - 0.002 * len(trace))
    return round(s, 3), flags


def _ascii_ok(trace):
    try:
        trace.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def correct_v4(trace, want, kind):
    """TIER correctness: is it right? Rejects when False."""
    if not terminal_ok(trace, want, kind):
        return False
    if not check_trace_v4(trace, want, kind):
        return False
    if not _ascii_ok(trace):
        return False
    if want.startswith("CANNOT TELL:"):
        return True
    need_eq = bool(re.fullmatch(r"-?\d+(\.\d+)?", want))  # numeric gold (gsm8k/math3/
    # synth/twin) must show equations; YES/NO/A/B/CANNOT-TELL prose is judge-scored
    return equations_ok(trace, require_found=need_eq)


def strict_v4(trace):
    """TIER strictness: is it shaped right? TIER-2 fallback (best-1, strict:false)
    when False. NOTE: coverage/check-shape live here, not in correctness: a right
    trace with a from-givens CHECK (v3's canonical 6+6+4 shape) is virtuous-enough
    to keep - rejecting it would repeat the v3 hard-coverage collapse."""
    lines = _nonempty_lines(trace)
    if lines and re.fullmatch(_ABS_RE, lines[-1]):
        return True  # abstention has no steps to violate structure
    return (check_coverage(trace) and check_differs(trace)
            and pairwise_ok(trace) and provenance_ok(trace))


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
    def __init__(self, model="deepseek-v4.1-flash",
                 base="https://opencode.ai/inference/go/openai/v1", effort=None):
        key = os.environ.get("OPENCODE_API_KEY")
        if not key:
            raise SystemExit("OPENCODE_API_KEY env var not set (export it; never commit it)")
        self.key, self.model, self.base, self.effort = key, model, base, effort
        self.session = os.environ.get("OPENCODE_SESSION_ID", "")

    def sample(self, prompt, k, n, temp):
        import time
        import urllib.error
        import urllib.request
        out = []
        for _ in range(k):
            body = {"model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": n, "temperature": temp}
            if self.effort:  # None = server default; "max" spends ~600 reasoning tokens (overkill here)
                body["reasoning_effort"] = self.effort
            for attempt in range(6):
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
                    text = d["choices"][0]["message"]["content"] or ""
                    if not text.strip():
                        raise urllib.error.HTTPError(req.full_url, 529, "empty content (shed load?)",
                                                     {}, None)
                    out.append(text)
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (429, 529) and attempt < 5:
                        wait = 10 * (2 ** attempt)
                        print(f"  [api] {self.model} HTTP {e.code}, "
                              f"retry {attempt + 1}/6 in {wait}s", flush=True)
                        time.sleep(wait)
                        continue
                    raise RuntimeError(f"opencode API {self.model} failed: HTTP {e.code}")
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    if attempt < 5:  # DNS/VPN flaps are transient: ride them out
                        wait = 10 * (2 ** attempt)
                        print(f"  [api] {self.model} net error ({str(e)[:60]}), "
                              f"retry {attempt + 1}/6 in {wait}s", flush=True)
                        time.sleep(wait)
                        continue
                    raise RuntimeError(f"opencode API {self.model} failed: {str(e)[:200]}")
                except Exception as e:
                    raise RuntimeError(f"opencode API {self.model} failed: {str(e)[:200]}")
        if len(out) != k:
            raise RuntimeError(f"opencode API {self.model}: got {len(out)}/{k} samples")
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
            out.append(f"GIVEN: a = {v}\nWANT: x\nFIRST: story order\n"
                       f"1. Value: 0 + {v} = {v}.\n2. Check: {v} - 0 = {v} matches.\n#### {v}")
        return out


_ABS_SLOTS = {"bags", "per_bag", "start", "contradiction", "unknown"}


def _v4_synth(rng):
    """One v4 synth prompt: weighted v4mix slice + family kind + abstention wrap."""
    prof = ms.PROFILES["v4mix"]
    x = rng.random() * sum(w for _, w in prof)
    for fn, w in prof:
        x -= w
        if x <= 0:
            break
    p, a = fn(rng)
    kinds = {id(ms.gen_math3): "math3", id(ms.gen_entail): "entail",
             id(ms.gen_explain_mc): "explain_mc", id(ms.gen_qa_abs): "qa_abs"}
    kind = kinds.get(id(fn), "synth")  # arith2/multi keepers stay "synth" (numeric)
    if kind == "qa_abs" and a in _ABS_SLOTS:
        a = "CANNOT TELL: " + a
    return p, a, kind


def build_prompts(n, gsm_frac, seed, version="v2"):
    rng = random.Random(seed)
    n_gsm, recs = int(n * gsm_frac), []
    for _ in range(n - n_gsm):  # synth: multi-step + word arithmetic, MODE=train
        if version == "v4":
            recs.append(_v4_synth(rng))
        else:
            p, a = (ms.gen_multi if rng.random() < 0.5 else ms.gen_arith2)(rng)
            recs.append((p, a, "synth"))
    if n_gsm:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        # dedicated stream: the GSM8K slice is identical across prompt versions
        # for the same (n, gsm_frac, seed), so A/B legs compare paired prompts
        idx = random.Random(seed + 999).sample(range(len(ds)), min(n_gsm, len(ds)))
        for i in idx:
            q, want = ds[i]["question"].strip(), gold_answer(ds[i]["answer"])
            if want is not None:
                recs.append((q, want, "gsm8k"))
    fmt = {"v1": (lambda p, k: v1_prompt(p, k)), "v2": (lambda p, k: v2_prompt(p)),
           "v3": (lambda p, k: v3_prompt(p)), "v4": (lambda p, k: v4_prompt(p))}[version]
    out = []
    for p, a, kind in recs:
        out.append((fmt(p, kind), a, kind))
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--backend", choices=["ollama", "hf", "mock", "api"], default="ollama")
    ap.add_argument("--model", default=None, help="override backend default (qwen3:4b / Qwen/Qwen3-4B / deepseek-v4.1-flash)")
    ap.add_argument("--effort", default="low", help="API backend only: reasoning effort (low fits easy items; max burns budget on hidden reasoning)")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--gsm_frac", type=float, default=0.5, help="fraction of prompts from GSM8K-train (0 = synth only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt_version", choices=["v1", "v2", "v3", "v4"], default="v3")
    ap.add_argument("--jobs", type=int, default=2,
                    help="parallel generation workers (API/ollama backends; HF forced to 1)")
    ap.add_argument("--resume", action="store_true",
                    help="skip prompts already present in --out (append mode for killed runs)")
    args = ap.parse_args()
    if args.backend == "hf" and args.jobs != 1:
        print("note: --backend hf forces --jobs 1 (transformers generate is not thread-safe)")
        args.jobs = 1
    if args.backend == "api":  # preflight: never burn 120 prompts into a dead network
        import socket
        from urllib.parse import urlparse
        host = urlparse(OpenCodeTeacher.__init__.__defaults__[1]).hostname or "opencode.ai"
        try:
            socket.gethostbyname(host)
        except OSError:
            raise SystemExit(f"DNS cannot resolve {host} (VPN down?) - refusing to start; "
                             f"fix the network and rerun (add --resume to keep prior rows)")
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
    from concurrent.futures import ThreadPoolExecutor

    def valid(c, want):
        return check_trace(c, want) and format_ok(c, args.prompt_version) and equations_ok(c)

    def gen_one_v4(rec):
        prompt, want, kind = rec
        try:
            conts = teacher.sample(prompt, k=args.k, n=args.max_tokens, temp=args.temp)
        except RuntimeError as e:
            return ([], 0, 0, 0, 0, f"skipped ({e})")

        def rank(raw_list):
            cand = []
            for raw in raw_list:
                c = normalize(raw)
                if not correct_v4(c, want, kind):
                    continue
                s, flags = virtue_score(c)
                cand.append((strict_v4(c), s, len(c), raw, c, flags))
            cand.sort(key=lambda t: (t[0], t[1], -t[2]), reverse=True)
            tier1 = [t for t in cand if t[0]][:2]
            keep = tier1 if tier1 else cand[:1]  # TIER-2: best-1 correct, strict:false
            return cand, keep

        cand, keep = rank(conts)
        pr = len(cand) / max(1, len(conts))
        rows = [(prompt, want, kind, c, pr, raw != c, s, flags, st)
                for st, s, _, raw, c, flags in keep]
        n_rat, n_strict = 0, sum(1 for t in keep if t[0])
        if not keep and want:  # rationalization (STaR): retry WITH the gold answer
            rprompt = (prompt + f"\n(The correct final answer is {want}. Show the steps that lead "
                                f"to it, following the same shape.)\n")
            try:
                conts2 = teacher.sample(rprompt, k=2, n=args.max_tokens, temp=args.temp)
            except RuntimeError:
                conts2 = []
            _, keep2 = rank(conts2)
            rows += [(prompt, want, kind, c, 0.25, raw != c, s, flags, st)
                     for st, s, _, raw, c, flags in keep2[:1]]
            n_rat = len(keep2[:1])
            n_strict += sum(1 for t in keep2[:1] if t[0])
        return (rows, len(keep), len(conts), n_rat, n_strict, None)

    def gen_one(rec):
        prompt, want, kind = rec
        try:
            conts = teacher.sample(prompt, k=args.k, n=args.max_tokens, temp=args.temp)
        except RuntimeError as e:
            return ([], 0, 0, 0, f"skipped ({e})")
        good = sorted([c for c in conts if valid(c, want)], key=len)[:2]  # keep best 2 shortest
        rows = [(prompt, want, kind, c, len(good) / max(1, len(conts))) for c in good]
        n_rat = 0
        if not good and want:  # rationalization (STaR): retry WITH the gold answer
            rprompt = (prompt + f"\n(The correct final answer is {want}. Show the steps that lead "
                                f"to it, following the same Rules.)\n")
            try:
                conts2 = teacher.sample(rprompt, k=2, n=args.max_tokens, temp=args.temp)
            except RuntimeError:
                conts2 = []
            good2 = sorted([c for c in conts2 if valid(c, want)], key=len)[:1]
            rows += [(prompt, want, kind, c, 0.25) for c in good2]  # original prompt stored (hint stripped)
            n_rat = len(good2)
        return (rows, len(good), len(conts), n_rat, None)

    is_v4 = args.prompt_version == "v4"
    gen = gen_one_v4 if is_v4 else gen_one
    if args.resume and os.path.exists(args.out):
        done = set()
        with open(args.out) as rf:
            for line in rf:
                try:
                    done.add(json.loads(line)["prefix"])
                except (json.JSONDecodeError, KeyError):
                    continue
        recs = [r for r in recs if r[0] not in done]
        print(f"resume: {len(done)} prompts already done, {len(recs)} to go", flush=True)
    kept, tot_c, tot_k, rat, strict_n = 0, 0, 0, 0, 0
    with open(args.out, "a" if args.resume else "w") as f:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for i, res in enumerate(pool.map(gen, recs)):
                rows, nc, nk, n_rat = res[0], res[1], res[2], res[3]
                n_strict, err = (res[4], res[5]) if is_v4 else (0, res[4])
                if err:
                    print(f"prompt {i} {err}", flush=True)
                    continue
                tot_c += nc
                tot_k += nk
                rat += n_rat
                strict_n += n_strict
                for row in rows:
                    rec = {"text": row[0] + row[3], "prefix": row[0],
                           "pass_rate": row[4], "source": row[2]}
                    if is_v4:
                        rec.update({"normalized": row[5], "virtue": row[6],
                                    "flags": row[7], "strict": row[8]})
                    f.write(json.dumps(rec) + "\n")
                    kept += 1
                if (i + 1) % 25 == 0:
                    f.flush()  # visible progress for long API runs (tail the .jsonl)
                    print(f"gen {i+1}/{len(recs)} kept={kept} pass@1={tot_c/max(1,tot_k):.2f}", flush=True)
    extra = f", strict {strict_n}/{kept}" if is_v4 else ""
    print(f"kept {kept} traces from {len(recs)} prompts -> {args.out} "
          f"(pass@1 {tot_c/max(1,tot_k):.2f}, {rat} via rationalization{extra})")


if __name__ == "__main__":
    main()

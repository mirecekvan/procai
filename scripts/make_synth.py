"""Synthetic training tasks in the SAME FAMILIES as eval_reason.py, different instances.

Why: ranking the right answer first works for most families (v3 base, scripts/diagnose.py: 31/53
by log-prob) while greedy decoding gets 17/53 - the model has the answer but a base LM
continues web text instead of answering. Short "prompt answer" documents teach the format;
the arithmetic / recall / sequence families also train an actual algorithm.

Held-out rule: the 53 eval prompts are the TEST SET. Nothing here may equal one of them
(checked below, hard failure) and the eval's own facts / instances are excluded by name, so
the score measures format + generalisation, not memorisation of the test. Facts the model
does not already know cannot be taught this way without leaking the test, so the fact
family only uses OTHER facts.

  .venv/bin/python scripts/make_synth.py --n 2000000 --out data/synth_v1.jsonl
"""
import argparse
import json
import os
import random
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval_reason import TASKS

EVAL_PROMPTS = {p.strip().lower() for p, _, _ in TASKS}
EVAL_FULL = {(p + " " + w).strip().lower() for p, w, _ in TASKS}

NAMES_F = ["Mia", "Lisa", "Emma", "Sara", "Nina", "Eva", "Zoe", "Ella", "Ruby", "Lucy", "Hana", "Kate"]
NAMES_M = ["Tom", "Ben", "Max", "Sam", "Leo", "Jack", "Adam", "Noah", "Finn", "Oscar", "Peter", "Dan"]
NAMES = NAMES_F + NAMES_M
ITEMS = ["apples", "pears", "cookies", "marbles", "stickers", "books", "pencils", "coins", "cards",
         "candies", "shells", "stamps", "balloons", "oranges", "eggs", "cups", "toys", "flowers"]
COLORS = ["red", "blue", "green", "yellow", "white", "black", "pink", "orange", "purple"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
NUMW = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
RAINBOW = ["Red", "orange", "yellow", "green", "blue", "indigo", "violet"]
NOUNS = ("river chair drum lantern apple table window garden bridge candle pillow mirror basket "
         "hammer ladder blanket kettle pencil button ribbon saddle anchor barrel compass feather "
         "magnet needle orchard pebble quilt rocket spoon tunnel umbrella violin wagon whistle "
         "zipper bucket cabin dolphin engine fabric glacier harbor island jungle kitchen meadow "
         "napkin ocean pocket rabbit signal tractor valley wallet yogurt").split()
THINGS = ["keys", "book", "phone", "hat", "coat", "ball", "map", "bag", "cup", "lamp", "glasses", "scarf"]
PLACES = [("drawer", "in"), ("shelf", "on"), ("table", "on"), ("box", "in"), ("closet", "in"),
          ("desk", "on"), ("basket", "in"), ("bed", "on"), ("bag", "in"), ("counter", "on")]
OBJECTS = ["marble", "button", "coin", "key", "stone", "shell", "ring", "feather", "ticket", "seed"]
WEATHER = [("rained", "rainy"), ("snowed", "snowy"), ("was sunny", "sunny"), ("was windy", "windy"),
           ("was cloudy", "cloudy"), ("was foggy", "foggy")]
LEGS = [("spider", "spiders", 8), ("dog", "dogs", 4), ("bird", "birds", 2), ("ant", "ants", 6),
        ("cat", "cats", 4), ("beetle", "beetles", 6), ("horse", "horses", 4), ("crab", "crabs", 10)]
SMALLW = ["Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]

# facts: (prompt, answer) - none of them is one of the 14 eval facts
CAPITALS = [("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Canada", "Ottawa"),
            ("Russia", "Moscow"), ("China", "Beijing"), ("Greece", "Athens"), ("Portugal", "Lisbon"),
            ("Austria", "Vienna"), ("Poland", "Warsaw"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
            ("Ireland", "Dublin"), ("Turkey", "Ankara"), ("Kenya", "Nairobi"), ("Australia", "Canberra"),
            ("Argentina", "Buenos Aires"), ("Cuba", "Havana"), ("India", "New Delhi"), ("Peru", "Lima"),
            ("Chile", "Santiago"), ("Finland", "Helsinki"), ("Hungary", "Budapest"), ("Belgium", "Brussels"),
            ("Switzerland", "Bern"), ("Denmark", "Copenhagen"), ("Netherlands", "Amsterdam")]
SYMBOLS = [("silver", "Ag"), ("iron", "Fe"), ("oxygen", "O"), ("sodium", "Na"), ("carbon", "C"),
           ("hydrogen", "H"), ("helium", "He"), ("copper", "Cu"), ("lead", "Pb"), ("potassium", "K"),
           ("nitrogen", "N"), ("calcium", "Ca"), ("zinc", "Zn"), ("tin", "Sn")]
OPPOSITES = [("up", "down"), ("big", "small"), ("fast", "slow"), ("happy", "sad"), ("old", "young"),
             ("full", "empty"), ("open", "closed"), ("early", "late"), ("wet", "dry"), ("tall", "short"),
             ("rich", "poor"), ("hard", "soft"), ("near", "far"), ("inside", "outside"), ("win", "lose"),
             ("cold", "warm"), ("good", "bad"), ("light", "heavy"), ("left", "right"), ("true", "false")]
FACTS = [("The red planet is", "Mars"), ("The planet with rings is", "Saturn"), ("The third planet from the Sun is", "Earth"),
         ("The Earth orbits the", "Sun"), ("The Moon orbits the", "Earth"), ("The largest ocean is the", "Pacific"),
         ("The longest river in Africa is the", "Nile"), ("Mount Fuji is in", "Japan"), ("A week has how many days? Answer:", "7"),
         ("A day has how many hours? Answer:", "24"), ("An hour has how many minutes? Answer:", "60"),
         ("A minute has how many seconds? Answer:", "60"), ("The sun sets in the", "west"),
         ("Humans see with their", "eyes"), ("Humans hear with their", "ears"), ("Plants need sunlight and", "water"), ("A triangle has how many sides? Answer:", "3"),
         ("A square has how many sides? Answer:", "4"), ("A spider has how many legs? Answer:", "8"),
         ("Bees make", "honey"), ("Cows give us", "milk"), ("The Statue of Liberty is in the city of New", "York"),
         ("The Amazon is a famous", "river"), ("The Sahara is a large", "desert"), ("A baby dog is called a", "puppy"),
         ("A baby cat is called a", "kitten"), ("A baby cow is called a", "calf")]
COMMON_ADJ = [("Snow is", "white"), ("Grass is", "green"), ("Lemons taste", "sour"), ("A stone is", "hard"),
              ("A feather is", "light"), ("Honey tastes", "sweet"), ("Salt tastes", "salty"), ("The night is", "dark"),
              ("Water is", "wet"), ("A rock is", "heavy"), ("A knife is", "sharp"), ("A pillow is", "soft"),
              ("The ocean is", "deep"), ("Elephants are", "big"), ("Mice are", "small"), ("A cheetah is", "fast"),
              ("A snail is", "slow"), ("Bananas are", "yellow"), ("Tomatoes are", "red"), ("Coal is", "black"),
              ("Milk is", "white"), ("The sun is", "hot"), ("A lion is", "dangerous"), ("Soup is usually", "hot")]
COMMON_CAN = [("A fish can", "swim"), ("A dog can", "bark"), ("A frog can", "jump"), ("A cat can", "purr"),
              ("A snake can", "crawl"), ("A cow can", "moo"), ("A duck can", "swim"), ("A monkey can", "climb"),
              ("A horse can", "run"), ("A plane can", "fly")]
COMMON_PLACE = [("A place where you sleep is a", "bedroom"), ("A place where food is cooked is a", "kitchen"),
                ("A place where sick people are treated is a", "hospital"), ("A place where children learn is a", "school"),
                ("A place where planes land is an", "airport"), ("A place where money is kept is a", "bank"),
                ("A place where animals are shown is a", "zoo"), ("A place where you buy bread is a", "bakery"),
                ("A place where films are shown is a", "cinema"), ("A place where you swim is a", "pool")]
COMMON_TOOL = [("You cut paper with", "scissors"), ("You write with a", "pen"), ("You eat soup with a", "spoon"),
               ("You wear shoes on your", "feet"), ("You wear a hat on your", "head"), ("You smell with your", "nose"),
               ("You tell time with a", "clock"), ("You open a door with a", "key"), ("You drink water from a", "glass"),
               ("Bees live in a", "hive"), ("Hens lay", "eggs"), ("Spiders spin", "webs"), ("Bears sleep through the", "winter")]


CAPITALS += [("Mexico", "Mexico City"), ("Iraq", "Baghdad"), ("Iran", "Tehran"), ("Vietnam", "Hanoi"),
             ("Thailand", "Bangkok"), ("Nigeria", "Abuja"), ("Ukraine", "Kyiv"), ("Romania", "Bucharest"),
             ("Serbia", "Belgrade"), ("Croatia", "Zagreb"), ("Colombia", "Bogota"), ("Morocco", "Rabat"),
             ("Ghana", "Accra"), ("Iceland", "Reykjavik"), ("Estonia", "Tallinn"), ("Latvia", "Riga"),
             ("Lithuania", "Vilnius"), ("Slovakia", "Bratislava"), ("Bulgaria", "Sofia"), ("Venezuela", "Caracas")]
SYMBOLS += [("platinum", "Pt"), ("neon", "Ne"), ("chlorine", "Cl"), ("magnesium", "Mg"), ("aluminum", "Al"),
            ("nickel", "Ni"), ("sulfur", "S"), ("phosphorus", "P"), ("uranium", "U"), ("fluorine", "F"),
            ("lithium", "Li"), ("silicon", "Si"), ("argon", "Ar"), ("iodine", "I")]
COMMON_ADJ += [("Lava is", "hot"), ("The desert is", "dry"), ("A rainforest is", "wet"), ("A mountain is", "tall"),
               ("A needle is", "sharp"), ("A balloon is", "light"), ("Seawater is", "salty"), ("Lemon juice is", "sour"),
               ("A turtle is", "slow"), ("A rocket is", "fast"), ("A diamond is", "hard"), ("A pillow is", "soft"),
               ("Steam is", "hot"), ("A freezer is", "cold"), ("A feather is", "light"), ("An elephant is", "huge")]
COMMON_CAN += [("A bee can", "sting"), ("A kangaroo can", "jump"), ("A whale can", "swim"), ("A parrot can", "talk"),
               ("A rabbit can", "hop"), ("An eagle can", "soar"), ("A dolphin can", "swim"), ("A cat can", "climb")]
COMMON_PLACE += [("A place where you buy medicine is a", "pharmacy"), ("A place where you catch a train is a", "station"),
                 ("A place where plays are performed is a", "theater"), ("A place where cars are parked is a", "garage"),
                 ("A place where you wash clothes is a", "laundry"), ("A place where you swim in the sea is a", "beach")]
COMMON_TOOL += [("You sweep the floor with a", "broom"), ("You dig a hole with a", "shovel"), ("You hit a nail with a", "hammer"),
                ("You brush your teeth with a", "toothbrush"), ("You cut bread with a", "knife"), ("You sit on a", "chair"),
                ("You sleep in a", "bed"), ("Cows eat", "grass"), ("Rabbits eat", "carrots"), ("Fish live in", "water"),
                ("Dogs wag their", "tails"), ("Bees collect", "nectar"), ("You listen to music with", "headphones"),
                ("You keep food cold in a", "fridge"), ("You see in the dark with a", "flashlight")]


def pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def pron(name):
    return "She" if name in NAMES_F else "He"


# the eval's arithmetic instances in canonical form; a commuted copy is the same fact
BLACK = {("+", (17, 25)), ("-", (100, 37)), ("*", (8, 12)), ("/", (144, 12)), ("+", (8, 15, 27)),
         ("*", (7, 9)), ("/", (50, 5)), ("-", (200, 75)), ("+", (5, 7, 8))}

# Held-out slice of the problem space. 2-digit addition has only 10^4 pairs and the generator
# draws ~10^5 of them, so every pair would be seen in training and "held out" would mean nothing.
# Instead ~10% of all instances (by hash of the operands) are NEVER generated for training;
# scripts/eval_arith.py draws its test problems from exactly that slice, so a correct answer
# there cannot be a memorised one.
MODE = "train"  # "train": skip held-out instances; "test": only held-out instances


def held(key):
    return zlib.crc32(repr(key).encode()) % 10 == 0


def usable(key):
    return held(key) if MODE == "test" else (not held(key) and key not in BLACK)


def _until(rng, fn):
    while True:
        key, out = fn(rng)
        if usable(key):
            return out


def _carries(a, b, sub=False):
    """Number of column carries (borrows) when adding (subtracting) a and b by hand."""
    n = c = 0
    while a or b or c:
        da, db = a % 10, b % 10
        t = da - db - c if sub else da + db + c
        c = int(t < 0) if sub else int(t > 9)
        n += c
        a //= 10
        b //= 10
    return n


BALANCE = False  # --balance: uniform over the number of carries instead of over the operands
_W = {}


def _carry_weight(hi, sub, k):
    """1 / P(k carries) under uniform operands: accepting with this weight flattens the histogram.
    Random operands almost never have 2-3 carries, which is exactly where a model that learned
    'no carry' fails (Lee et al. 2023 sample by carry count for this reason)."""
    key = (hi, sub)
    if key not in _W:
        r = random.Random(7)
        cnt = {}
        for _ in range(20000):
            a, b = r.randint(0, hi), r.randint(0, hi)
            if sub:
                a, b = max(a, b), min(a, b)
            q = _carries(a, b, sub)
            cnt[q] = cnt.get(q, 0) + 1
        top = max(cnt.values())
        _W[key] = {q: n / top for q, n in cnt.items()}  # acceptance prob = P(q)/maxP inverted below
    return _W[key].get(k, 1.0)


def _balanced(rng, hi, sub):
    while True:
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        if sub:
            a, b = max(a, b), min(a, b)
        if not BALANCE or rng.random() < min(1.0, 0.05 / max(_carry_weight(hi, sub, _carries(a, b, sub)), 1e-3)):
            return a, b


def _add(rng, hi=None):
    hi = hi or (99 if rng.random() < 0.55 else 999)
    a, b = _balanced(rng, hi, False)
    return ("+", tuple(sorted((a, b)))), (f"What is {a} + {b}? Answer:", str(a + b))


def _sub(rng, hi=None):
    hi = hi or (99 if rng.random() < 0.55 else 999)
    a, b = _balanced(rng, hi, True)
    return ("-", (a, b)), (f"What is {a} - {b}? Answer:", str(a - b))


def _mul(rng, hi=None):
    hi = hi or (12 if rng.random() < 0.7 else 25)
    a, b = rng.randint(2, hi), rng.randint(2, hi)
    return ("*", tuple(sorted((a, b)))), (f"What is {a} times {b}? Answer:", str(a * b))


def _div(rng, hi=None):
    hi = hi or (12 if rng.random() < 0.7 else 25)
    b, q = rng.randint(2, hi), rng.randint(2, 25)
    return ("/", (b * q, b)), (f"What is {b * q} divided by {b}? Answer:", str(q))


def _add3(rng, hi=None):
    hi = hi or (40 if rng.random() < 0.7 else 99)
    a, b, c = rng.randint(1, hi), rng.randint(1, hi), rng.randint(1, hi)
    return ("+", tuple(sorted((a, b, c)))), (f"What is {a} + {b} + {c}? Answer:", str(a + b + c))


def _prec(rng, hi=None):
    """Order of operations: the answer needs two steps in the right order."""
    form = rng.randrange(4)
    a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 12)
    if form == 0:
        t, v = f"{a} + {b} times {c}", a + b * c
    elif form == 1:
        t, v = f"({a} + {b}) times {c}", (a + b) * c
    elif form == 2:
        t, v = f"{a} times {b} + {c}", a * b + c
    else:
        a, b = max(a * b, c), min(a * b, c)  # a - b >= 0 with a product on the left
        t, v = f"{a} - {b} + {c}", a - b + c
    return ("p", form, a, b, c), (f"What is {t}? Answer:", str(v))


ARITH_TIERS = {"add2": lambda r: _add(r, 99), "sub2": lambda r: _sub(r, 99), "add3": lambda r: _add(r, 999),
               "sub3": lambda r: _sub(r, 999), "times12": lambda r: _mul(r, 12), "times25": lambda r: _mul(r, 25),
               "div": _div, "sum3": _add3, "prec": _prec}


def _trace_add_text(a, b):
    """Pure formatter: addition columns least-significant first, zero-padded to max width.

    `4827+3956` -> prefix `What is 4827 + 3956? Work:`, continuation
    `7+6+0=13 2+5+1=8 8+9+0=17 4+3+1=8 Answer: 8783`. Each column is
    da+db+carry_in=total (total 0-19, carry_out implicit: 1 iff total>9). No
    overflow column: 999+999 traces 3 columns and the leading `1` of `1998`
    is the final carry, which the model must prepend."""
    ncols = max(len(str(a)), len(str(b)))
    carry, cols = 0, []
    for i in range(ncols):
        da, db = (a // 10 ** i) % 10, (b // 10 ** i) % 10
        t = da + db + carry
        cols.append(f"{da}+{db}+{carry}={t}")
        carry = int(t > 9)
    return f"What is {a} + {b}? Work:", f"{' '.join(cols)} Answer: {a + b}"


def _trace_sub_text(a, b):
    """Pure formatter: subtraction columns least-significant first (a>=b).

    `824-457` -> `4-7-0=7 2-5-1=6 8-4-1=3 Answer: 367`. Each column is
    da-db-borrow_in=(diff mod 10), borrow_out implicit (1 iff da-db-borrow<0).
    Zero-padded to max width; a leading `0` column (e.g. 100-7) means the
    answer has fewer digits than the columns."""
    ncols = max(len(str(a)), len(str(b)))
    borrow, cols = 0, []
    for i in range(ncols):
        da, db = (a // 10 ** i) % 10, (b // 10 ** i) % 10
        d = da - db - borrow
        cols.append(f"{da}-{db}-{borrow}={d % 10}")
        borrow = int(d < 0)
    return f"What is {a} - {b}? Work:", f"{' '.join(cols)} Answer: {a - b}"


def _trace_add(rng, hi=None):
    hi = hi or (99 if rng.random() < 0.55 else 999)
    a, b = _balanced(rng, hi, False)
    return ("+", tuple(sorted((a, b)))), _trace_add_text(a, b)


def _trace_sub(rng, hi=None):
    hi = hi or (99 if rng.random() < 0.55 else 999)
    a, b = _balanced(rng, hi, True)
    return ("-", (a, b)), _trace_sub_text(a, b)


def gen_trace(rng):
    """Work-mode scratchpad: fixed-shape least-significant-column-first traces.

    Addition: `What is 4827 + 3956? Work: 7+6+0=13 2+5+1=8 8+9+0=17 4+3+1=8
    Answer: 8783` (columns ones->thousands, da+db+carry_in=total, carry implicit;
    unequal lengths zero-padded: 45+7 -> `5+7+0=12 4+0+1=5 Answer: 52`).
    Subtraction: `What is 824 - 457? Work: 4-7-0=7 2-5-1=6 8-4-1=3 Answer: 367`
    (diff mod 10, borrow implicit). Token-clean on the digit tokenizer (single
    tokens ` 7`,`+`,`6`,`+`,`0`,`=`,`1`,`3`,` Answer`,`:`, 7-8 tokens/column).
    Training operands are hi<=999 ONLY (<=3 digits; 4+ digits NEVER generated,
    keeping the length test pure); keys reuse ("+"/"-") so the hash-held-out
    slice is shared with direct mode. Prefix ends after `Work:`.

    Explicit non-prediction: direct-mode add4 (scripts/eval_arith.py, `What is
    A + B? Answer:` with 4-digit operands) is expected to stay ~0 after trace
    training. The trace teaches the Work format, not direct length generalisation.
    """
    return _until(rng, _trace_add if rng.random() < 0.5 else _trace_sub)


def gen_arith(rng):
    fn = rng.choices([_add, _sub, _mul, _div, _add3], [28, 25, 20, 15, 12])[0]
    return _until(rng, fn)


def gen_multi(rng):
    """Multi-step: operator precedence and two-step word problems."""
    if rng.random() < 0.5:
        return _until(rng, _prec)
    def two_step(r):
        n = pick(r, NAMES_F + NAMES_M); it = pick(r, ITEMS)
        a, b = r.randint(2, 30), r.randint(1, 20); c = r.randint(1, a + b)
        return ("w2", a, b, c), (f"{n} has {a} {it}. {pron(n)} buys {b} more and gives away {c}. "
                                 f"How many {it} now? Answer:", str(a + b - c))
    return _until(rng, two_step)


def gen_arith2(rng):
    r = rng.random()
    def add(rr):
        n = pick(rr, NAMES_F + NAMES_M); it = pick(rr, ITEMS); a, b = rr.randint(1, 20), rr.randint(1, 20)
        return ("wa", a, b), (f"{n} has {a} {it}. {pron(n)} buys {b} more. How many {it}? Answer:", str(a + b))
    def sub(rr):
        n = pick(rr, NAMES_F + NAMES_M); it = pick(rr, ITEMS); a = rr.randint(3, 25); b = rr.randint(1, a)
        return ("ws", a, b), (f"{n} had {a} {it}. {pron(n)} gave away {b}. How many {it} are left? Answer:", str(a - b))
    def bag(rr):
        c1, c2 = rr.sample(COLORS, 2); it = pick(rr, ["balls", "beads", "cubes", "blocks"]); a, b = rr.randint(1, 15), rr.randint(1, 15)
        return ("wb", a, b), (f"A bag has {a} {c1} and {b} {c2} {it}. Total? Answer:", str(a + b))
    def pages(rr):
        n = pick(rr, NAMES_F + NAMES_M); d1, d2 = rr.sample(DAYS, 2); a, b = rr.randint(5, 30), rr.randint(5, 30)
        return ("wp", a, b), (f"{n} read {a} pages on {d1} and {b} on {d2}. Total? Answer:", str(a + b))
    def legs(rr):
        s_, p_, k = pick(rr, LEGS); m = rr.randint(2, 10)
        return ("wl", k, m), (f"A {s_} has {k} legs. {SMALLW[m - 2]} {p_} have how many? Answer:", str(k * m))
    def dozen(rr):
        n = rr.randint(1, 10); it = pick(rr, ["eggs", "roses", "donuts", "pencils", "buns"])
        return ("wd", n), (f"{NUMW[n - 1].capitalize()} dozen {it} is how many? Answer:", str(12 * n))
    fn = (add if r < 0.22 else sub if r < 0.40 else bag if r < 0.55 else pages if r < 0.68
          else legs if r < 0.85 else dozen)
    return _until(rng, fn)


def gen_fact(rng):
    r = rng.random()
    if r < 0.28:
        c, cap = pick(rng, CAPITALS); return f"The capital of {c} is", cap
    if r < 0.42:
        e, s = pick(rng, SYMBOLS); return f"The chemical symbol for {e} is", s
    if r < 0.57:
        a, b = pick(rng, OPPOSITES)
        if rng.random() < 0.5: a, b = b, a
        return f"The opposite of {a} is", b
    p, a = pick(rng, FACTS); return p, a


def gen_seq(rng):
    r = rng.random()
    if r < 0.45:
        s, d = rng.randint(0, 40), rng.choice([1, 2, 3, 4, 5, 10, -1, -2, -5, -10])
        xs = [s + d * i for i in range(7)]
        if min(xs) < 0: return gen_seq(rng)
        k = rng.randint(4, 6); return ", ".join(map(str, xs[:k])) + ",", str(xs[k])
    if r < 0.55:
        a, b = rng.randint(1, 3), rng.randint(1, 3); xs = [a, b]
        while len(xs) < 8: xs.append(xs[-1] + xs[-2])
        k = rng.randint(5, 7); return ", ".join(map(str, xs[:k])) + ",", str(xs[k])
    if r < 0.62:
        xs = [2 ** i for i in range(1, 9)]; k = rng.randint(3, 6); return ", ".join(map(str, xs[:k])) + ",", str(xs[k])
    if r < 0.72:
        i = rng.randrange(7); k = rng.randint(3, 4)
        return ", ".join(DAYS[(i + j) % 7] for j in range(k)) + ",", DAYS[(i + k) % 7]
    if r < 0.82:
        i = rng.randrange(12); k = rng.randint(3, 4)
        return ", ".join(MONTHS[(i + j) % 12] for j in range(k)) + ",", MONTHS[(i + k) % 12]
    if r < 0.92:
        i = rng.randrange(0, 8); k = rng.randint(3, 4)
        return ", ".join(NUMW[i + j] for j in range(k)) + ",", NUMW[i + k]
    i = rng.randrange(0, 3); k = rng.randint(3, 4)
    seq = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"][i * 3:]
    return ", ".join(seq[:k]) + ",", seq[k]


def gen_common(rng):
    r = rng.random()
    pool = (COMMON_ADJ if r < 0.4 else COMMON_CAN if r < 0.6 else COMMON_PLACE if r < 0.8 else COMMON_TOOL)
    return pick(rng, pool)


def gen_recall(rng):
    r = rng.random()
    if r < 0.28:
        k = rng.randint(4, 7); ws = rng.sample(NOUNS, k)
        ords = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
        if rng.random() < 0.3:
            return f"Meeting notes: {', '.join(ws)}. The last item was", ws[-1]
        j = rng.randrange(min(k, 5)); return f"Meeting notes: {', '.join(ws)}. The {ords[j]} item was", ws[j]
    if r < 0.42:
        n = str(rng.randint(100, 999999)); return f"Remember this number: {n}. The number was", n
    if r < 0.58:
        a, b = rng.sample(NAMES_F + NAMES_M, 2); t = pick(rng, THINGS)
        (p1, w1), (p2, w2) = rng.sample(PLACES, 2)
        verb = "them" if t.endswith("s") else "it"; be = "are" if t.endswith("s") else "is"
        return (f"{a} put the {t} {w1} the {p1}. {b} moved {verb} to the {p2}. "
                f"The {t} {be} now {w2} the"), p2
    if r < 0.72:
        c1, c2 = rng.sample(COLORS, 2); o1, o2 = rng.sample(OBJECTS, 2); art = lambda w: "an" if w[0] in "aeiou" else "a"
        pick_first = rng.random() < 0.5
        c, o = (c1, o1) if pick_first else (c2, o2)
        return (f"The {c1} box contains {art(o1)} {o1}. The {c2} box contains {art(o2)} {o2}. "
                f"The {c} box contains {art(o)}"), o
    if r < 0.86:
        a, b, c = rng.sample(NAMES_F + NAMES_M, 3)
        adj = rng.choice([("taller", "tallest", "shortest"), ("older", "oldest", "youngest"),
                          ("faster", "fastest", "slowest"), ("heavier", "heaviest", "lightest")])
        if rng.random() < 0.5:
            return f"{a} is {adj[0]} than {b}. {b} is {adj[0]} than {c}. The {adj[1]} is", a
        return f"{a} is {adj[0]} than {b}. {b} is {adj[0]} than {c}. The {adj[2]} is", c
    if r < 0.94:
        d = rng.randint(0, 4); w = rng.sample(WEATHER, 3); q = rng.randrange(3)
        s = " ".join(f"On {DAYS[d + i]} it {w[i][0]}." for i in range(3))
        return f"{s} {DAYS[d + q]} was", w[q][1]
    ws = rng.sample(COLORS + ["tiger", "river", "seven", "stone", "silver", "cloud"], 3)
    return f"The password is {' '.join(ws)}. The password is {' '.join(ws[:2])}", ws[2]


# --- gapped recall: distance curriculum (paper 2609.16183) ---
# Frozen distractor filler: pottery-workshop prose, DISJOINT from longctx_check
# FILLER_TEXT (science prose). No digits; avoids NOUNS/COLORS/OBJECTS/THINGS/
# PLACES/NAMES/ITEMS/DAYS/MONTHS vocab and every EVAL_PROMPTS substring (checked).
GAP_FILLER_SENTENCES = [
    "The potter shapes wet clay on the turning wheel each morning.",
    "Fresh glaze waits in covered jars beside the studio wall.",
    "Thick dust settles over the unused molds and tools.",
    "The apprentice wipes the workbench after every long shift.",
    "Soft light falls through the high narrow panes at noon.",
    "Clay dust hangs gently in the still warm air.",
    "The kiln cools slowly through the quiet night hours.",
    "Finished vases line the wooden racks along the corridor.",
    "The master checks each rim for chips and rough edges.",
    "A damp cloth covers the half formed bowls nearby.",
    "Pale slip pools around the base of the tall jug.",
    "The wheel hums steady while the hands guide the form.",
    "New batches rest under plastic sheets until they stiffen.",
    "The studio orders fresh pigment from the distant supplier.",
    "Careful notes record each heating cycle and its steady outcome.",
    "Dull thuds echo from the wedging room next door.",
    "Rows of mugs and saucers wait for their glaze.",
    "A quiet radio plays low behind the mixing bench.",
    "The floor stays damp near the wide washing trough.",
    "Thick gloves hang beside the heavy apron on its peg.",
    "The potter trims the foot of each leather hard pot.",
    "Small test tiles show how the glaze will settle.",
    "Evening settles over the rooftops while the kiln still glows.",
    "Morning brings new orders and the promise of steady work.",
]
GAP_PLACES = ["shed", "vault", "gate", "storage unit", "bike lock", "garage", "cellar", "boathouse"]
GAP_MAX_TOK = 512
GAP_TOK_PER_WORD = 1.62  # measured 369 tok / 228 w on bpe_v3_12000_digits


def _gap_filler(rng, gap_tok):
    """Frozen-distractor filler of ~gap_tok tokens: tile GAP_FILLER_SENTENCES whole
    (always ends at a sentence end, cf. longctx_check sec 6 snap-back)."""
    if gap_tok < 4:
        return ""  # true gap~0: the curriculum's easy end is adjacent, like gen_recall
    target = int(gap_tok / GAP_TOK_PER_WORD)
    if target < 3:
        return ""
    start = rng.randrange(len(GAP_FILLER_SENTENCES))
    words, i = [], 0
    while len(words) < target:
        words.extend(GAP_FILLER_SENTENCES[(start + i) % len(GAP_FILLER_SENTENCES)].split())
        i += 1
    return " ".join(words)


def _recall_gap_inner(rng):
    r = rng.random()
    gap_tok = rng.randint(0, GAP_MAX_TOK)  # uniform [0, 512]: the distance curriculum
    filler = _gap_filler(rng, gap_tok)
    if r < 0.50:  # numeric code: 4-digit, disjoint by length from the probe's 5-digit NEEDLE_CODES
        place = pick(rng, GAP_PLACES)
        code = str(rng.randint(1000, 9999))
        t = rng.randrange(4)
        needle = (f"The {place} code is {code}." if t == 0 else
                  f"The combination for the {place} is {code}." if t == 1 else
                  f"Note: the {place} opens with {code}." if t == 2 else
                  f"Reminder: {place} code {code}.")
        t = rng.randrange(4)
        query = (f"The {place} code is" if t == 0 else
                 f"The combination for the {place} is" if t == 1 else
                 f"The {place} opens with" if t == 2 else
                 f"What is the {place} code? Answer:")
        key, ans = ("rgc", place, code), code
    elif r < 0.80:  # word list: singular NOUNS + list headers, never the eval's plural Meeting-notes list
        k = rng.randint(4, 7)
        ws = rng.sample(NOUNS, k)
        items = ", ".join(ws)
        t = rng.randrange(3)
        needle = (f"Supply list: {items}." if t == 0 else
                  f"Inventory: {items}." if t == 1 else f"Packing note: {items}.")
        ords = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
        if rng.random() < 0.3:
            t = rng.randrange(3)
            query = ("The last item was" if t == 0 else "What was the last item? Answer:" if t == 1
                     else f"Item {k} on the list was")
            key, ans = ("rgl", tuple(ws), -1), ws[-1]
        else:
            j = rng.randrange(min(k, 5))
            t = rng.randrange(3)
            query = (f"The {ords[j]} item was" if t == 0 else f"What was the {ords[j]} item? Answer:"
                     if t == 1 else f"Item {j + 1} on the list was")
            key, ans = ("rgl", tuple(ws), j), ws[j]
    else:  # crate: "crate", never the eval's "box", so no EVAL_PROMPTS substring can match
        c1, c2 = rng.sample(COLORS, 2)
        o1, o2 = rng.sample(OBJECTS, 2)
        art = lambda w: "an" if w[0] in "aeiou" else "a"
        first = rng.random() < 0.5
        c, o = (c1, o1) if first else (c2, o2)
        if rng.random() < 0.5:
            needle = (f"The {c1} crate holds {art(o1)} {o1}. "
                      f"The {c2} crate holds {art(o2)} {o2}.")
        else:
            needle = (f"Stored: {art(o1)} {o1} in the {c1} crate, "
                      f"{art(o2)} {o2} in the {c2} crate.")
        t = rng.randrange(3)
        query = (f"The {c} crate holds {art(o)}" if t == 0 else
                 f"The {c} crate contains {art(o)}" if t == 1 else
                 f"What is in the {c} crate? Answer:")
        key, ans = ("rgb", c1, o1, c2, o2, first), o
    prefix = needle if not filler else f"{needle} {filler}"
    return key, (f"{prefix} {query}", ans, gap_tok)


def gen_recall_gap(rng):
    """Gapped recall: needle fact + frozen-distractor gap (uniform 0-512 tok) + query.

    Motivation (paper 2609.16183): fixed-state recurrences fail gapped recall because
    training never shows gaps (interference under sparse supervision); a distance
    curriculum (gap uniform [0, max], success-gated ramp) fixes it 0.02 -> 1.00.
    ProcAI's gen_recall glues fact+query adjacent (gap~0); this family teaches
    retrieval across interference.

    Format reuses longctx_check section 6 (NEEDLE + FILLER + QUESTION) with DISJOINT
    content: 4-digit codes (probe uses 5-digit NEEDLE_CODES), crate/list paraphrases,
    pottery-workshop GAP_FILLER_SENTENCES (probe uses science FILLER_TEXT). Same fact,
    varied needle/question wording (Lee et al. hybrid-memory paraphrase finding).
    Keys ("rgc"/"rgl"/"rgb") go through usable(), so the 10% hash-held-out slice is
    never generated; EVAL_PROMPTS/EVAL_FULL substrings are dropped in main().

    Returns (prefix, answer, gap_tok) for {"text", "prefix", "gap"} rows; prefix ends
    at the query so answer-masked training puts loss on the answer only.

    Build:
      .venv/bin/python scripts/make_synth.py --profile recall --n 200000 --out data/synth_recall.jsonl
      .venv/bin/python scripts/build_synth_masked.py data/synth_recall.jsonl data/synth_recall
    """
    return _until(rng, _recall_gap_inner)


# --- v4 families (spec section 4-5): math3 / entail / explain_mc / qa_abs ---
# Same conventions: _inner returns (key, (q, gold)) via _until; digits in
# questions; gold recomputed honestly (no arithmetic inside f-strings).

DISTRACTOR = "It is Tuesday."


def _math3_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    t = rng.randrange(4)
    if t == 0:  # buy bags, then give away
        a = rng.randint(2, 200)
        b = rng.randint(2, 9)
        per = rng.randint(2, 12)
        bag_total = b * per
        total = a + bag_total
        c = rng.randint(1, total - 1)
        gold = total - c
        q = (f"{n} has {a} {it}. {pron(n)} buys {b} bags with {per} {it} each, "
             f"then gives away {c}. How many {it} now?")
        return ("m3", 0, a, b, per, c), (q, str(gold))
    if t == 1:  # price x qty + fee - discount
        qty = rng.randint(2, 30)
        price = rng.randint(2, 25)
        fee = rng.randint(1, 50)
        subtotal = qty * price
        with_fee = subtotal + fee
        disc = rng.randint(1, with_fee - 1)
        gold = with_fee - disc
        q = (f"{n} buys {qty} {it} at {price} coins each and pays a {fee} coin fee, "
             f"then gets a {disc} coin discount. How many coins in total?")
        return ("m3", 1, qty, price, fee, disc), (q, str(gold))
    if t == 2:  # give away, double, split evenly (built backwards so it divides)
        each = rng.randint(2, 50)
        s = rng.randint(2, 6)
        g = rng.randint(1, 50)
        double_total = each * s
        if double_total % 2 == 1:
            each = each + 1
            double_total = each * s
        base = double_total // 2
        a = base + g
        left = a - g
        doubled = left * 2
        gold = doubled // s
        q = (f"{n} has {a} {it}. {pron(n)} gives away {g}, doubles what is left, "
             f"then splits the pile equally into {s} boxes. How many {it} in each box?")
        return ("m3", 2, a, g, s), (q, str(gold))
    # buy more, eat some, find some
    a = rng.randint(2, 200)
    b = rng.randint(1, 100)
    mid = a + b
    c = rng.randint(1, mid - 1)
    d = rng.randint(1, 100)
    left = mid - c
    gold = left + d
    q = (f"{n} has {a} {it}. {pron(n)} buys {b} more, eats {c}, then finds {d}. "
         f"How many {it} now?")
    return ("m3", 3, a, b, c, d), (q, str(gold))


def gen_math3(rng):
    """3-op word problems; operands <= 999; distractor sentence 50%."""
    q, gold = _until(rng, _math3_inner)
    if rng.random() < 0.5:  # wording only, not part of key (cf. recall_gap)
        q = DISTRACTOR + " " + q
    return (q, gold)


ENTAIL_ADJ = ["taller", "older", "faster", "heavier", "bigger", "longer"]
ENTAIL_HAS = [("spiders", "spider", "8 legs", "6 legs"), ("dogs", "dog", "4 legs", "6 legs"),
              ("birds", "bird", "2 legs", "4 legs"), ("ants", "ant", "6 legs", "8 legs"),
              ("cats", "cat", "4 legs", "2 legs"), ("beetles", "beetle", "6 legs", "8 legs"),
              ("horses", "horse", "4 legs", "2 legs"), ("crabs", "crab", "10 legs", "8 legs"),
              ("birds", "bird", "feathers", "fur"), ("fish", "fish", "gills", "lungs")]
ENTAIL_ISA = [("robins", "robin", "birds", "fish"), ("salmon", "salmon", "fish", "birds"),
              ("roses", "rose", "flowers", "trees"), ("oaks", "oak", "trees", "flowers"),
              ("bees", "bee", "insects", "birds"), ("whales", "whale", "mammals", "fish")]
ENTAIL_WHO = ["Pip", "Rex", "Momo", "Kit", "Zed", "Lulu"]
ENTAIL_IF = [("it rains", "the grass is wet", "the grass is dry"),
             ("it snows", "the road is white", "the road is dry"),
             ("the bell rings", "class is over", "class goes on"),
             ("the lamp is on", "the room is bright", "the room stays dark"),
             ("the oven is hot", "the bread bakes", "the bread stays cold"),
             ("a plant gets water", "it stays green", "it turns brown"),
             ("{n} is at school", "{n} is not at home", "{n} is at home"),
             ("{n} is asleep", "{n} is quiet", "{n} is singing")]


def _art(w):
    return "an" if w[0] in "aeiou" else "a"


def _entail_inner(rng):
    sub = rng.randrange(3)
    yes = rng.random() < 0.5  # polarity NOT in key: facts held out together
    if sub == 0:  # transitive comparison chain
        a, b, c = rng.sample(NAMES, 3)
        adj = pick(rng, ENTAIL_ADJ)
        ai = ENTAIL_ADJ.index(adj)
        if yes:
            q = (f"{a} is {adj} than {b}. {b} is {adj} than {c}. "
                 f"Is {a} {adj} than {c}? Answer YES or NO:")
            return ("ent", 0, a, b, c, ai), (q, "YES")
        q = (f"{a} is {adj} than {b}. {b} is {adj} than {c}. "
             f"Is {c} {adj} than {a}? Answer YES or NO:")
        return ("ent", 0, a, b, c, ai), (q, "NO")
    if sub == 1:  # category syllogism
        if rng.random() < 0.6:
            i = rng.randrange(len(ENTAIL_HAS))
            plural, sing, attr_t, attr_f = ENTAIL_HAS[i]
            owner = pick(rng, NAMES)
            asked = attr_t if yes else attr_f
            q = (f"All {plural} have {attr_t}. {owner} has a pet {sing}. "
                 f"Does the {sing} have {asked}? Answer YES or NO:")
            return ("ent", 1, i, owner), (q, "YES" if yes else "NO")
        i = rng.randrange(len(ENTAIL_ISA))
        plural, sing, cat_t, cat_f = ENTAIL_ISA[i]
        who = pick(rng, ENTAIL_WHO)
        asked = cat_t if yes else cat_f
        q = (f"All {plural} are {cat_t}. {who} is {_art(sing)} {sing}. "
             f"Is {who} {_art(asked)} {asked}? Answer YES or NO:")
        return ("ent", 1, "isa", i, who), (q, "YES" if yes else "NO")
    # if-then with stated rule (modus ponens; NO asks the incompatible opposite)
    i = rng.randrange(len(ENTAIL_IF))
    ant, cons, not_cons = ENTAIL_IF[i]
    extra = ()
    if "{n}" in ant:  # person rule: slot a name so no rule is fully held out
        who = pick(rng, NAMES)
        ant, cons, not_cons = ant.format(n=who), cons.format(n=who), not_cons.format(n=who)
        extra = (who,)
    ant_cap = ant[0].upper() + ant[1:]
    asked = cons if yes else not_cons
    q = (f"If {ant}, {cons}. {ant_cap}. Is it true that {asked}? Answer YES or NO:")
    return ("ent", 2, i) + extra, (q, "YES" if yes else "NO")


def gen_entail(rng):
    """Grade-school logic: chains / syllogisms / if-then; gold exactly YES/NO."""
    return _until(rng, _entail_inner)


# WHY as multiple choice: (question variants, correct, wrong-but-tempting).
# Wrong answers are often TRUE but not the reason, or a common misconception
# (cold water, sun circling earth). 10-year-old science only.
EXPLAIN_MC = [
    (("Ice floats on water. Why?", "Why does ice float on water?"),
     "Ice floats because it is less dense than water.", "Ice feels colder than water."),
    (("Day and night happen. Why?",),
     "The Earth spins around.", "The Sun moves around the Earth."),
    (("Seasons change. Why?", "Why do seasons change?"),
     "The Earth tilts as it goes around the Sun.", "The Sun gets hotter in summer."),
    (("Shadows happen. Why?",),
     "Light is blocked by something.", "Darkness comes out of things."),
    (("Iron rusts in rain. Why?",),
     "Iron reacts with air and water.", "Iron gets tired in the rain."),
    (("We chew food. Why?", "Why do we chew food?"),
     "Small pieces are easier to digest.", "Cold food tastes better."),
    (("Water turns to ice in the freezer. Why?",),
     "Cold takes heat away so water hardens.", "The freezer paints water white."),
    (("Magnets stick to the fridge. Why?",),
     "Magnets pull on iron in the door.", "Magnets are sticky like glue."),
    (("Echoes happen. Why?",),
     "Sound bounces off walls.", "Walls make their own sound."),
    (("Rain falls from clouds. Why?",),
     "Water drops grow heavy and fall.", "Birds squeeze the clouds."),
    (("Plants are green. Why?",),
     "Green color helps catch sunlight.", "Plants drink green water."),
    (("We sweat when hot. Why?", "Why do we sweat when hot?"),
     "Sweat cools the skin as it dries.", "Sweat warms the skin."),
    (("A ball falls down. Why?",),
     "Gravity pulls it down.", "Air pushes it down."),
    (("The Moon looks different shapes. Why?",),
     "We see different lit parts as it moves.", "Clouds chew pieces off the Moon."),
    (("Soap cleans hands. Why?",),
     "Soap lifts dirt so water can wash it off.", "Soap burns dirt with heat."),
    (("Bread rises. Why?",),
     "Tiny bubbles grow inside the dough.", "The oven stretches the bread."),
    (("We hear thunder after lightning. Why?", "Why do we hear thunder after lightning?"),
     "Sound travels slower than light.", "Thunder waits its turn."),
    (("Metal feels cold. Why?",),
     "Metal takes heat from your hand fast.", "Metal makes cold air."),
    (("Birds fly south in winter. Why?", "Why do birds fly south in winter?"),
     "To find food and warmth.", "Because they like long trips."),
    (("A cut stops bleeding. Why?",),
     "Blood thickens and plugs the cut.", "Blood runs out."),
    (("Stars twinkle. Why?", "Why do stars twinkle?"),
     "Air moves the starlight on its way down.", "Stars blink their eyes."),
    (("Ice melts in your hand. Why?",),
     "Your hand warms the ice.", "Your hand squeezes water out."),
    (("A plant bends toward light. Why?",),
     "It grows toward light to catch more.", "Wind pushes it that way."),
    (("Wool keeps you warm. Why?",),
     "Wool traps warm air near your body.", "Wool makes its own heat."),
    (("A boat floats. Why?",),
     "It pushes aside enough water to hold it up.", "It is painted light colors."),
    (("Sugar disappears in tea. Why?",),
     "Sugar spreads tiny pieces through the tea.", "Heat eats the sugar."),
    (("A mirror shows your face. Why?",),
     "It bounces light back to your eyes.", "Pictures live inside mirrors."),
    (("Leaves fall in autumn. Why?", "Why do leaves fall in autumn?"),
     "Trees rest and drop leaves for winter.", "Leaves get too heavy."),
    (("A balloon pops. Why?",),
     "Air inside pushes too hard on the skin.", "Cold air outside breaks it."),
    (("We shiver when cold. Why?", "Why do we shiver when cold?"),
     "Shaking makes heat in muscles.", "Cold air shakes our bones."),
    (("A rainbow appears. Why?",),
     "Sunlight splits into colors in rain drops.", "The sky paints colors for fun."),
    (("Ants march in a line. Why?", "Why do ants march in a line?"),
     "They follow smell trails left by others.", "They hold hands."),
    (("Milk sours. Why?",),
     "Tiny germs grow and change the milk.", "Air paints it sour."),
    (("A candle goes out when covered. Why?",),
     "It uses up the air it needs to burn.", "The lid scares the flame."),
    (("Our hearts beat faster when running. Why?",),
     "Muscles need more blood fast.", "Running shakes the heart."),
    (("Snow is white. Why?",),
     "Tiny ice bits bounce all light back.", "Clouds paint it white."),
    (("A door creaks. Why?",),
     "Dry parts rub and shake.", "The door is talking."),
    (("Fish have gills. Why?", "Why do fish have gills?"),
     "Gills take air from water.", "Gills help fish taste food."),
    (("Shadows are longer in the evening. Why?",),
     "Low sun slants light sideways.", "Shadows stretch to sleep."),
    (("We blink. Why?", "Why do we blink?"),
     "Blinks wash and wet the eyes.", "Eyes need naps."),
    (("A compass points north. Why?",),
     "Its needle lines up with the Earth.", "It points to the nearest city."),
    (("Bread gets hard when old. Why?",),
     "Water leaves the bread.", "Bread grows bones."),
]
explain_mc = EXPLAIN_MC  # lowercase alias (spec names the family explain_mc)


def _explain_mc_inner(rng):
    i = rng.randrange(len(EXPLAIN_MC))
    qs, correct, wrong = EXPLAIN_MC[i]
    qi = rng.randrange(len(qs))
    if rng.random() < 0.5:
        q = f"{qs[qi]} A) {correct} B) {wrong} Answer:"
        return ("emc", i, 0, qi), (q, "A")
    q = f"{qs[qi]} A) {wrong} B) {correct} Answer:"
    return ("emc", i, 1, qi), (q, "B")


def gen_explain_mc(rng):
    """WHY multiple choice; option order randomized, gold records it (A/B)."""
    return _until(rng, _explain_mc_inner)


def _abs_missing_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    t = rng.randrange(3)
    if t == 0:  # bags deleted
        a = rng.randint(2, 30)
        per = rng.randint(2, 12)
        q = (f"{n} has {a} {it}. {pron(n)} buys some bags with {per} {it} each. "
             f"How many {it} now?")
        return ("absm", 0, a, per), (q, "bags")
    if t == 1:  # per-bag deleted
        a = rng.randint(2, 30)
        b = rng.randint(2, 9)
        q = f"{n} has {a} {it}. {pron(n)} buys {b} bags of {it}. How many {it} now?"
        return ("absm", 1, a, b), (q, "per_bag")
    # start deleted
    b = rng.randint(2, 9)
    per = rng.randint(2, 12)
    q = (f"{n} buys {b} bags with {per} {it} each. {pron(n)} already had some {it}. "
         f"How many {it} now?")
    return ("absm", 2, b, per), (q, "start")


def gen_abs_missing(rng):
    """One fact deleted; gold is the slot name (bags/per_bag/start)."""
    return _until(rng, _abs_missing_inner)


def _abs_contra_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    a = rng.randint(5, 30)
    b = rng.randint(5, 30)
    if a == b:
        b = b + 1
    q = (f"{n} has {a} {it}. {pron(n)} counts again and has {b} {it}. "
         f"{pron(n)} buys no more. How many {it}?")
    return ("absc", a, b), (q, "contradiction")


def gen_abs_contra(rng):
    """Two facts conflict; gold slot is 'contradiction'."""
    return _until(rng, _abs_contra_inner)


def _abs_unknown_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    m = pick(rng, NAMES)
    while m == n:  # else the question would be answerable
        m = pick(rng, NAMES)
    a = rng.randint(2, 30)
    q = f"{n} has {a} {it}. How many {it} does {m} have?"
    return ("absu", a), (q, "unknown")


def gen_abs_unknown(rng):
    """Question asks about an entity never defined; gold slot is 'unknown'."""
    return _until(rng, _abs_unknown_inner)


def _abs_missing_twin_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    t = rng.randrange(3)
    a = rng.randint(2, 30)
    b = rng.randint(2, 9)
    per = rng.randint(2, 12)
    bag_total = b * per
    gold = a + bag_total
    if t == 2:  # same sentence order as the start-deleted template
        q = (f"{n} buys {b} bags with {per} {it} each. {pron(n)} already had {a} {it}. "
             f"How many {it} now?")
        return ("abst", 2, a, b, per), (q, str(gold))
    q = (f"{n} has {a} {it}. {pron(n)} buys {b} bags with {per} {it} each. "
         f"How many {it} now?")
    return ("abst", t, a, b, per), (q, str(gold))


def gen_abs_missing_twin(rng):
    """Answerable twin of gen_abs_missing (facts present, gold is a number)."""
    return _until(rng, _abs_missing_twin_inner)


def _abs_contra_twin_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    a = rng.randint(5, 30)
    q = (f"{n} has {a} {it}. {pron(n)} counts again and has {a} {it}. "
         f"{pron(n)} buys no more. How many {it}?")
    return ("abst", 3, a), (q, str(a))


def gen_abs_contra_twin(rng):
    """Answerable twin of gen_abs_contra (recount agrees, gold is a number)."""
    return _until(rng, _abs_contra_twin_inner)


def _abs_unknown_twin_inner(rng):
    n = pick(rng, NAMES)
    it = pick(rng, ITEMS)
    m = pick(rng, NAMES)
    while m == n:
        m = pick(rng, NAMES)
    a = rng.randint(2, 30)
    b = rng.randint(2, 30)
    q = f"{n} has {a} {it}. {m} has {b} {it}. How many {it} does {m} have?"
    return ("abst", 4, a, b), (q, str(b))


def gen_abs_unknown_twin(rng):
    """Answerable twin of gen_abs_unknown (facts present, gold is a number)."""
    return _until(rng, _abs_unknown_twin_inner)


def gen_qa_abs(rng):
    """50/50 abstain vs same-shape answerable (anti-refusal-poisoning mix)."""
    if rng.random() < 0.5:
        return pick(rng, [gen_abs_missing, gen_abs_contra, gen_abs_unknown])(rng)
    twins = [gen_abs_missing_twin, gen_abs_contra_twin, gen_abs_unknown_twin]
    return pick(rng, twins)(rng)


FAMILIES = [(gen_arith, 28), (gen_multi, 10), (gen_arith2, 12), (gen_fact, 8), (gen_seq, 9), (gen_common, 7), (gen_recall, 20)]
# stage 2: the same families, numbers-heavy (profile "arith"); facts / common stay as format keepers
PROFILES = {"default": FAMILIES,
            # stage 4: balanced, for answer-only training (short-answer families need weight to keep their format)
            "mixed": [(gen_arith, 26), (gen_multi, 8), (gen_arith2, 8), (gen_fact, 16), (gen_seq, 10),
                      (gen_common, 18), (gen_recall, 14)],
            "arith": [(gen_arith, 52), (gen_multi, 16), (gen_arith2, 14), (gen_seq, 6), (gen_recall, 8),
                      (gen_fact, 2), (gen_common, 2)],
            # Work-mode scratchpad experiment: trace-heavy; direct-mode add4 expected to stay ~0
            "trace": [(gen_trace, 62), (gen_arith, 12), (gen_multi, 8), (gen_arith2, 6), (gen_seq, 4),
                      (gen_recall, 6), (gen_fact, 1), (gen_common, 1)],
            # Gapped-recall distance curriculum + direct-answer keepers (adjacent recall,
            # fact, common, seq hold the short-answer format while gaps are learned)
            "recall": [(gen_recall_gap, 60), (gen_recall, 15), (gen_fact, 10),
                       (gen_common, 10), (gen_seq, 5)]}
# v4 mix (spec section 5, synth-only slice; gsm8k comes from the teacher script)
PROFILES["v4mix"] = [(gen_math3, 20), (gen_entail, 15), (gen_explain_mc, 10),
                     (gen_qa_abs, 20), (gen_arith2, 5), (gen_multi, 5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--out", default="data/synth_v1.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="default")
    ap.add_argument("--balance", action="store_true", help="carry-balanced addition / subtraction")
    args = ap.parse_args()
    global BALANCE
    BALANCE = args.balance
    rng = random.Random(args.seed)
    gens, weights = zip(*PROFILES[args.profile])
    counts = {g.__name__: 0 for g in gens}
    dropped = 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        written = 0
        while written < args.n:
            fn = rng.choices(gens, weights)[0]
            res = fn(rng)
            if len(res) == 3:  # gen_recall_gap: (prefix, answer, gap_tok)
                p, a, gap = res
                extra = {"gap": gap}
            else:
                p, a = res
                extra = {}
            end = "." if (rng.random() < 0.25 and not a.isdigit() and not p.endswith(",")
                          and not p.endswith("Work:")) else ""
            text = f"{p} {a}{end}"
            low = text.lower()
            # an eval item, or a text that CONTAINS an eval prompt or prompt+answer (a longer sequence
            # "one, two, three, four, five" contains the test "one, two, three," -> "four")
            if any(e in low for e in EVAL_PROMPTS) or any(e in low for e in EVAL_FULL):
                dropped += 1
                continue
            f.write(json.dumps({"text": text, "prefix": p, **extra}) + "\n")
            counts[fn.__name__] += 1
            written += 1
    print(f"wrote {written} examples to {args.out}; dropped {dropped} that equalled an eval item")
    print({k: v for k, v in counts.items()})


if __name__ == "__main__":
    main()

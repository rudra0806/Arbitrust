"""
The actual, usable application: ask a question, get a routed answer.
Calls the local model up to 3 times; if all 3 agree, returns that answer
for free. If they disagree, escalates to the API model once.
"""
import sys
import re
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from gateway.models import LocalModel, APIModel, _post_with_retry

N_SAMPLES = 3


class LocalModelSampled(LocalModel):
    """
    Subclass of LocalModel that overrides temperature to 0.7 for
    genuine self-consistency sampling across multiple calls.
    Keeps temperature=0 in LocalModel untouched for benchmark reproducibility.
    """
    def __call__(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": self.num_predict,
                "num_ctx": self.NUM_CTX,
            },
        }
        t0 = time.perf_counter()
        try:
            resp = _post_with_retry(
                self.OLLAMA_URL,
                headers={"Content-Type": "application/json"},
                payload=payload,
                timeout=self.TIMEOUT,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"LocalModel ({self.model}) error: {exc}") from exc

        latency = time.perf_counter() - t0
        data = resp.json()

        done_reason = data.get("done_reason")
        truncated = (done_reason == "length")

        return {
            "text": data["message"]["content"],
            "latency_s": round(latency, 3),
            "tokens_in": data.get("prompt_eval_count", 0),
            "tokens_out": data.get("eval_count", 0),
            "truncated": truncated,
        }


from datetime import datetime, timedelta

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

_DAY_OFFSET_PATTERNS = [
    re.compile(r"if today is (\w+),?\s*what day (?:is it|will it be)\s*(\d+)\s*days?\s*from (?:now|today)", re.IGNORECASE),
    re.compile(r"what day (?:is it|will it be)\s*(\d+)\s*days?\s*after (\w+)", re.IGNORECASE),
    re.compile(r"(\d+)\s*days?\s*after (\w+)\s*is what day", re.IGNORECASE),
    re.compile(r"(\w+)\s*plus\s*(\d+)\s*days?\s*is what day", re.IGNORECASE),
]

def try_day_offset_calculator(prompt: str):
    for pattern in _DAY_OFFSET_PATTERNS:
        m = pattern.search(prompt)
        if not m:
            continue
        groups = m.groups()
        # Figure out which group is the day name vs the number, since
        # patterns above have them in different orders.
        day_str, num_str = None, None
        for g in groups:
            if g.lower() in _WEEKDAYS:
                day_str = g.lower()
            elif g.isdigit():
                num_str = g
        if day_str is None or num_str is None:
            continue
        start_idx = _WEEKDAYS.index(day_str)
        n = int(num_str)
        result_idx = (start_idx + n) % 7
        return _WEEKDAYS[result_idx].capitalize()
    return None


# ---------------------------------------------------------------------------
# FAILURE MODE 1 FIX: Deterministic ranking calculator
# LLMs often fail multi-entity ordering (e.g. 3/3 confident wrong answers)
# despite correct intermediate comparisons. When a prompt presents a clear
# list of entity-number pairs and a ranking/comparison goal, compute it
# directly in Python rather than risking model agreement on an unsorted answer.
# ---------------------------------------------------------------------------

_RANKING_STOPWORDS = {
    'In', 'On', 'At', 'For', 'To', 'From', 'With', 'By', 'After', 'Before',
    'If', 'When', 'Then', 'The', 'A', 'An', 'And', 'Or', 'But', 'Who', 'What',
    'Which', 'Where', 'Why', 'How', 'Rank', 'List', 'Order', 'Sort', 'Find',
    'Four', 'Three', 'Two', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten',
    'First', 'Second', 'Third', 'Last', 'City', 'Runner', 'Person'
}

_PAIR_PATTERN = re.compile(
    r'\b([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z][a-zA-Z0-9_-]*)*)'
    r'(?::\s*|\s+(?:(?i:is|has|had|was|at|with|scored|finished(?:\s+in|\s+at)?))\s*[:=-]?\s*|\s*[:=-]\s*|\s*\(\s*|\s+)'
    r'(-?\$?\d+(?:\.\d+)?)'
    r'(?:\s*((?i:million|billion|thousand|hundred|k|m|b)))?\b'
)

_ASCENDING_PHRASES = [
    r"youngest\s+to\s+oldest",
    r"smallest\s+to\s+largest",
    r"lowest\s+to\s+highest",
    r"least\s+to\s+most",
    r"fastest\s+to\s+slowest",
    r"shortest\s+to\s+tallest",
    r"shortest\s+to\s+longest",
    r"ascending",
]

_DESCENDING_PHRASES = [
    r"oldest\s+to\s+youngest",
    r"largest\s+to\s+smallest",
    r"highest\s+to\s+lowest",
    r"most\s+to\s+least",
    r"slowest\s+to\s+fastest",
    r"tallest\s+to\s+shortest",
    r"longest\s+to\s+shortest",
    r"descending",
]

_ASCENDING_KEYWORDS = [
    r"\bwho\s+finished\s+first\b",
    r"\bfinished\s+first\b",
    r"\bwho\s+is\s+first\b",
    r"\bfirst\b",
    r"\bfastest\b",
    r"\blowest\b",
    r"\byoungest\b",
    r"\bsmallest\b",
    r"\bleast\b",
    r"\bminimum\b",
    r"\bmin\b",
]

_DESCENDING_KEYWORDS = [
    r"\bwho\s+finished\s+last\b",
    r"\bfinished\s+last\b",
    r"\bwho\s+is\s+last\b",
    r"\blast\b",
    r"\bslowest\b",
    r"\boldest\b",
    r"\blargest\b",
    r"\bmost\b",
    r"\bhighest\b",
    r"\bmaximum\b",
    r"\bmax\b",
    r"\bbiggest\b",
    r"\btallest\b",
]

def try_ranking_calculator(prompt: str):
    # WHY: Failure Mode 1 showed local models confidently agreeing on wrong entity
    # rankings/winners (e.g. Dana over Beth despite Beth having a lower race time).
    # Extracting and sorting in Python bypasses the LLM for deterministic ranking tasks.
    pairs = []
    seen_names = set()
    for m in _PAIR_PATTERN.finditer(prompt):
        name = m.group(1).strip()
        if name in _RANKING_STOPWORDS or name.split()[0] in _RANKING_STOPWORDS:
            continue
        if name in seen_names:
            continue
        num_str = m.group(2).replace("$", "")
        unit = (m.group(3) or "").lower()
        try:
            val = float(num_str)
        except ValueError:
            continue
        if unit in ("million", "m"):
            val *= 1_000_000
        elif unit in ("billion", "b"):
            val *= 1_000_000_000
        elif unit in ("thousand", "k"):
            val *= 1_000
        elif unit == "hundred":
            val *= 100
        seen_names.add(name)
        pairs.append((name, val))

    if len(pairs) < 2:
        return None

    # Detect ascending vs descending direction
    is_ascending = None
    for p in _ASCENDING_PHRASES:
        if re.search(p, prompt, re.IGNORECASE):
            is_ascending = True
            break
    if is_ascending is None:
        for p in _DESCENDING_PHRASES:
            if re.search(p, prompt, re.IGNORECASE):
                is_ascending = False
                break
    if is_ascending is None:
        has_asc = any(re.search(kw, prompt, re.IGNORECASE) for kw in _ASCENDING_KEYWORDS)
        has_desc = any(re.search(kw, prompt, re.IGNORECASE) for kw in _DESCENDING_KEYWORDS)
        if has_asc and not has_desc:
            is_ascending = True
        elif has_desc and not has_asc:
            is_ascending = False

    if is_ascending is None:
        return None

    # Sort pairs according to direction
    sorted_pairs = sorted(pairs, key=lambda x: x[1], reverse=(not is_ascending))
    sorted_names = [p[0] for p in sorted_pairs]

    # Distinguish single top/bottom entity questions ("Who finished first?")
    # from full list requests ("List these four people...", "Rank these cities...")
    is_single = (
        bool(re.search(r"\b(who|which\s+(?:person|runner|city|one|team)?)\b", prompt, re.IGNORECASE))
        and not bool(re.search(r"\b(list|rank|order|sort|all)\b", prompt, re.IGNORECASE))
        and not bool(re.search(r"\b\w+\s+to\s+\w+\b", prompt, re.IGNORECASE))
    )

    if is_single:
        return sorted_names[0]
    else:
        return ", ".join(sorted_names)


# ---------------------------------------------------------------------------
# Deterministic percentage/discount and unit-conversion calculators
# ---------------------------------------------------------------------------

def _format_calc_number(val: float, currency_symbol: str = "") -> str:
    """Format a deterministic calculator number cleanly without float artifacts."""
    rounded_int = round(val)
    if abs(val - rounded_int) < 1e-9:
        num_str = str(int(rounded_int))
    elif currency_symbol:
        if abs(val * 100 - round(val * 100)) < 1e-6:
            num_str = f"{val:.2f}"
        else:
            num_str = f"{round(val, 4):g}"
    else:
        rounded = round(val, 6)
        num_str = f"{rounded:.6f}".rstrip("0").rstrip(".")
        if num_str == "-0":
            num_str = "0"
    return f"{currency_symbol}{num_str}"


_PCT_TOKEN_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"(\$?)\s*(-?\d[\d,]*(?:\.\d+)?)")

_WHAT_PCT_OF_RE = re.compile(
    r"(?:what\s+percent(?:age)?\s+of\s+(\$?\s*-?\d[\d,]*(?:\.\d+)?)\s+is\s+(\$?\s*-?\d[\d,]*(?:\.\d+)?)"
    r"|(\$?\s*-?\d[\d,]*(?:\.\d+)?)\s+is\s+what\s+percent(?:age)?\s+of\s+(\$?\s*-?\d[\d,]*(?:\.\d+)?))",
    re.IGNORECASE,
)
_PCT_CHANGE_RE = re.compile(
    r"(?:percent(?:age)?\s+(change|increase|decrease))\s+from\s+(\$?\s*-?\d[\d,]*(?:\.\d+)?)\s+to\s+(\$?\s*-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_SAVINGS_INTENT_RE = re.compile(
    r"\b(?:save|saved|savings|discount\s+amount|amount\s+(?:saved|off))\b",
    re.IGNORECASE,
)
_FINAL_PRICE_INTENT_RE = re.compile(
    r"\b(?:final|sale|discounted|new|pay|total|after)\b",
    re.IGNORECASE,
)
_DECREASE_INTENT_RE = re.compile(
    r"\b(?:off|discount(?:ed)?|decrease(?:d)?|reduce(?:d)?|minus|less|lower(?:ed)?)\b",
    re.IGNORECASE,
)
_INCREASE_INTENT_RE = re.compile(
    r"\b(?:increase(?:d)?|plus|add(?:ed)?|markup|tax|tip|raise(?:d)?|more|higher)\b",
    re.IGNORECASE,
)
_OF_INTENT_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b)\s+of\s+(\$?\s*-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def _parse_num_token(raw: str) -> tuple[float, str]:
    s = raw.strip()
    currency = "$" if s.startswith("$") else ""
    val = float(s.lstrip("$").replace(",", "").strip())
    return val, currency


def try_percentage_calculator(prompt: str):
    """Deterministically solve clear percentage, discount, and percent-change prompts."""
    if not prompt or len(prompt) > 300:
        return None

    m_what = _WHAT_PCT_OF_RE.search(prompt)
    if m_what and not _PCT_TOKEN_RE.search(prompt):
        if m_what.group(1) is not None:
            whole, _ = _parse_num_token(m_what.group(1))
            part, _ = _parse_num_token(m_what.group(2))
        else:
            part, _ = _parse_num_token(m_what.group(3))
            whole, _ = _parse_num_token(m_what.group(4))
        if whole == 0:
            return None
        return f"{_format_calc_number((part / whole) * 100.0)}%"

    m_chg = _PCT_CHANGE_RE.search(prompt)
    if m_chg and not _PCT_TOKEN_RE.search(prompt):
        kind = m_chg.group(1).lower()
        old_val, _ = _parse_num_token(m_chg.group(2))
        new_val, _ = _parse_num_token(m_chg.group(3))
        if old_val == 0:
            return None
        pct_change = ((new_val - old_val) / old_val) * 100.0
        if kind == "decrease":
            pct_change = -pct_change
        return f"{_format_calc_number(pct_change)}%"

    pct_matches = list(_PCT_TOKEN_RE.finditer(prompt))
    if len(pct_matches) != 1:
        return None

    pct_match = pct_matches[0]
    pct = float(pct_match.group(1).replace(",", ""))

    # Extract remaining numbers outside the percentage token; require exactly one base number
    remainder = prompt[:pct_match.start()] + " " + prompt[pct_match.end():]
    base_matches = list(_NUM_TOKEN_RE.finditer(remainder))
    if len(base_matches) != 1:
        return None

    currency = base_matches[0].group(1)
    base = float(base_matches[0].group(2).replace(",", ""))

    has_dec = bool(_DECREASE_INTENT_RE.search(prompt))
    has_inc = bool(_INCREASE_INTENT_RE.search(prompt))
    has_of = bool(_OF_INTENT_RE.search(prompt))

    if has_dec and not has_inc:
        if _SAVINGS_INTENT_RE.search(prompt) and not _FINAL_PRICE_INTENT_RE.search(prompt):
            result = base * (pct / 100.0)
        else:
            result = base * (1.0 - pct / 100.0)
        return _format_calc_number(result, currency)

    if has_inc and not has_dec:
        result = base * (1.0 + pct / 100.0)
        return _format_calc_number(result, currency)

    if has_of and not has_dec and not has_inc:
        result = base * (pct / 100.0)
        return _format_calc_number(result, currency)

    return None


# Unit conversion definitions: alias -> (category, factor_to_base_or_none, display_unit)
_UNIT_DEFS: dict[str, tuple[str, float | None, str]] = {
    # Length (base: meter)
    "kilometers": ("length", 1000.0, "km"),
    "kilometres": ("length", 1000.0, "km"),
    "kilometer": ("length", 1000.0, "km"),
    "kilometre": ("length", 1000.0, "km"),
    "km": ("length", 1000.0, "km"),
    "meters": ("length", 1.0, "meters"),
    "metres": ("length", 1.0, "meters"),
    "meter": ("length", 1.0, "meters"),
    "metre": ("length", 1.0, "meters"),
    "m": ("length", 1.0, "m"),
    "centimeters": ("length", 0.01, "cm"),
    "centimetres": ("length", 0.01, "cm"),
    "centimeter": ("length", 0.01, "cm"),
    "centimetre": ("length", 0.01, "cm"),
    "cm": ("length", 0.01, "cm"),
    "millimeters": ("length", 0.001, "mm"),
    "millimetres": ("length", 0.001, "mm"),
    "millimeter": ("length", 0.001, "mm"),
    "millimetre": ("length", 0.001, "mm"),
    "mm": ("length", 0.001, "mm"),
    "miles": ("length", 1609.344, "miles"),
    "mile": ("length", 1609.344, "miles"),
    "mi": ("length", 1609.344, "miles"),
    "yards": ("length", 0.9144, "yards"),
    "yard": ("length", 0.9144, "yards"),
    "yd": ("length", 0.9144, "yards"),
    "feet": ("length", 0.3048, "feet"),
    "foot": ("length", 0.3048, "feet"),
    "ft": ("length", 0.3048, "ft"),
    "inches": ("length", 0.0254, "inches"),
    "inch": ("length", 0.0254, "inches"),
    "in": ("length", 0.0254, "inches"),
    # Mass / Weight (base: gram)
    "kilograms": ("mass", 1000.0, "kg"),
    "kilogram": ("mass", 1000.0, "kg"),
    "kilos": ("mass", 1000.0, "kg"),
    "kilo": ("mass", 1000.0, "kg"),
    "kg": ("mass", 1000.0, "kg"),
    "grams": ("mass", 1.0, "grams"),
    "gram": ("mass", 1.0, "grams"),
    "g": ("mass", 1.0, "g"),
    "milligrams": ("mass", 0.001, "mg"),
    "milligram": ("mass", 0.001, "mg"),
    "mg": ("mass", 0.001, "mg"),
    "pounds": ("mass", 453.59237, "lbs"),
    "pound": ("mass", 453.59237, "lbs"),
    "lbs": ("mass", 453.59237, "lbs"),
    "lb": ("mass", 453.59237, "lbs"),
    "ounces": ("mass", 28.349523125, "oz"),
    "ounce": ("mass", 28.349523125, "oz"),
    "oz": ("mass", 28.349523125, "oz"),
    "metric tons": ("mass", 1_000_000.0, "tonnes"),
    "metric ton": ("mass", 1_000_000.0, "tonnes"),
    "tonnes": ("mass", 1_000_000.0, "tonnes"),
    "tonne": ("mass", 1_000_000.0, "tonnes"),
    # Temperature (affine)
    "celsius": ("temp", None, "°C"),
    "centigrade": ("temp", None, "°C"),
    "c": ("temp", None, "°C"),
    "fahrenheit": ("temp", None, "°F"),
    "f": ("temp", None, "°F"),
    "kelvin": ("temp", None, "K"),
    "k": ("temp", None, "K"),
    # Time (base: second)
    "milliseconds": ("time", 0.001, "ms"),
    "millisecond": ("time", 0.001, "ms"),
    "ms": ("time", 0.001, "ms"),
    "seconds": ("time", 1.0, "seconds"),
    "second": ("time", 1.0, "seconds"),
    "secs": ("time", 1.0, "seconds"),
    "sec": ("time", 1.0, "seconds"),
    "s": ("time", 1.0, "seconds"),
    "minutes": ("time", 60.0, "minutes"),
    "minute": ("time", 60.0, "minutes"),
    "mins": ("time", 60.0, "minutes"),
    "min": ("time", 60.0, "minutes"),
    "hours": ("time", 3600.0, "hours"),
    "hour": ("time", 3600.0, "hours"),
    "hrs": ("time", 3600.0, "hours"),
    "hr": ("time", 3600.0, "hours"),
    "h": ("time", 3600.0, "hours"),
    "days": ("time", 86400.0, "days"),
    "day": ("time", 86400.0, "days"),
    "d": ("time", 86400.0, "days"),
    "weeks": ("time", 604800.0, "weeks"),
    "week": ("time", 604800.0, "weeks"),
    "wks": ("time", 604800.0, "weeks"),
    "wk": ("time", 604800.0, "weeks"),
    # Speed (base: m/s)
    "meters per second": ("speed", 1.0, "m/s"),
    "metres per second": ("speed", 1.0, "m/s"),
    "m/s": ("speed", 1.0, "m/s"),
    "mps": ("speed", 1.0, "m/s"),
    "kilometers per hour": ("speed", 1.0 / 3.6, "km/h"),
    "kilometres per hour": ("speed", 1.0 / 3.6, "km/h"),
    "km/h": ("speed", 1.0 / 3.6, "km/h"),
    "kph": ("speed", 1.0 / 3.6, "km/h"),
    "kmh": ("speed", 1.0 / 3.6, "km/h"),
    "miles per hour": ("speed", 1609.344 / 3600.0, "mph"),
    "mph": ("speed", 1609.344 / 3600.0, "mph"),
    "feet per second": ("speed", 0.3048, "ft/s"),
    "ft/s": ("speed", 0.3048, "ft/s"),
    "fps": ("speed", 0.3048, "ft/s"),
    "knots": ("speed", 1852.0 / 3600.0, "knots"),
    "knot": ("speed", 1852.0 / 3600.0, "knots"),
    "kts": ("speed", 1852.0 / 3600.0, "knots"),
    "kt": ("speed", 1852.0 / 3600.0, "knots"),
}

_UNIT_ALT = "|".join(re.escape(u) for u in sorted(_UNIT_DEFS.keys(), key=len, reverse=True))
_UNIT_TOKEN = rf"(?:(?:°\s*|degrees?\s+)?(?:{_UNIT_ALT}))(?=\b|[^a-zA-Z])"
_CONVERT_FORWARD_RE = re.compile(
    rf"(?:\bconvert\s+|\bwhat\s+is\s+)?(-?\d[\d,]*(?:\.\d+)?)\s*({_UNIT_TOKEN})\s+(?:to|into|in)\s+({_UNIT_TOKEN})",
    re.IGNORECASE,
)
_CONVERT_HOW_MANY_RE = re.compile(
    rf"\bhow\s+many\s+({_UNIT_TOKEN})\s+(?:are\s+)?in\s+(-?\d[\d,]*(?:\.\d+)?)\s*({_UNIT_TOKEN})",
    re.IGNORECASE,
)


def _normalize_unit_key(raw_unit: str) -> str:
    cleaned = re.sub(r"^(?:°\s*|degrees?\s+)", "", raw_unit.strip(), flags=re.IGNORECASE)
    return " ".join(cleaned.lower().split())


def _convert_temperature(val: float, src_display: str, dst_display: str) -> float:
    if src_display == dst_display:
        return val
    if src_display == "°C":
        celsius = val
    elif src_display == "°F":
        celsius = (val - 32.0) * 5.0 / 9.0
    else:
        celsius = val - 273.15

    if dst_display == "°C":
        return celsius
    elif dst_display == "°F":
        return celsius * 9.0 / 5.0 + 32.0
    return celsius + 273.15


def try_unit_conversion_calculator(prompt: str):
    """Deterministically convert length, mass, temperature, time, or speed units."""
    if not prompt or len(prompt) > 250:
        return None

    m_fwd = _CONVERT_FORWARD_RE.search(prompt)
    m_hm = _CONVERT_HOW_MANY_RE.search(prompt)

    if m_hm:
        raw_val = m_hm.group(2)
        raw_src = m_hm.group(3)
        raw_dst = m_hm.group(1)
    elif m_fwd:
        raw_val = m_fwd.group(1)
        raw_src = m_fwd.group(2)
        raw_dst = m_fwd.group(3)
    else:
        return None

    src_key = _normalize_unit_key(raw_src)
    dst_key = _normalize_unit_key(raw_dst)
    if src_key not in _UNIT_DEFS or dst_key not in _UNIT_DEFS:
        return None

    src_cat, src_factor, src_display = _UNIT_DEFS[src_key]
    dst_cat, dst_factor, dst_display = _UNIT_DEFS[dst_key]
    if src_cat != dst_cat:
        return None

    # Avoid converting multi-number compound prompts
    if len(re.findall(r"-?\d[\d,]*(?:\.\d+)?", prompt)) != 1:
        return None

    val = float(raw_val.replace(",", ""))
    if src_cat == "temp":
        converted = _convert_temperature(val, src_display, dst_display)
    else:
        converted = val * (src_factor / dst_factor)

    return f"{_format_calc_number(converted)} {dst_display}"


# ---------------------------------------------------------------------------
# Answer matching and grounding logic (moved to shared module gateway.answer_matching)
# ---------------------------------------------------------------------------
from gateway.answer_matching import (
    extract_numbers,
    is_grounded,
    _CONCLUDING_PATTERNS,
    clean_text_full,
    extract_candidate_answer,
)
from gateway.request_log import (
    log_request,
    calculate_cost,
    get_cached_answer,
    cache_answer,
    CALCULATOR_ASSUMED_TOKENS_IN,
    CALCULATOR_ASSUMED_TOKENS_OUT,
)


def ask(prompt: str, verbose: bool = True, log: bool = True):
    t0 = time.perf_counter()

    # Exact-question cache: return verified answers immediately without model calls
    cached = get_cached_answer(prompt)
    if cached is not None:
        latency_s = time.perf_counter() - t0
        if verbose:
            print(f"  [CACHE] Returning cached verified answer ({cached['source']}).", file=sys.stderr)
        if log:
            log_request(
                source=cached["source"],
                latency_s=latency_s,
                prompt=prompt,
                samples_agreed=cached["samples_agreed"],
                api_cost_usd=0.0,
                est_avoided_usd=cached["est_avoided_usd"],
            )
        return {
            "answer": cached["answer"],
            "source": cached["source"],
            "samples_agreed": cached["samples_agreed"],
            "agreed_count": cached["agreed_count"],
            "total_samples": cached["total_samples"],
            "confidence": cached["confidence"],
            "cached": True,
        }

    # Deterministic calculators (day-offset, ranking, percentage, unit conversion)
    for calc_name, calc_fn in (
        ("day-offset", try_day_offset_calculator),
        ("ranking", try_ranking_calculator),
        ("percentage", try_percentage_calculator),
        ("unit-conversion", try_unit_conversion_calculator),
    ):
        calc_answer = calc_fn(prompt)
        if calc_answer is not None:
            latency_s = time.perf_counter() - t0
            if verbose:
                print(f"  [CALCULATOR] Detected {calc_name} question, computed directly: {calc_answer}", file=sys.stderr)
            est_avoided = calculate_cost(CALCULATOR_ASSUMED_TOKENS_IN, CALCULATOR_ASSUMED_TOKENS_OUT)
            cache_answer(
                prompt=prompt,
                answer=calc_answer,
                source="calculator",
                samples_agreed=None,
                agreed_count=None,
                total_samples=None,
                confidence=1.0,
                est_avoided_usd=est_avoided,
            )
            if log:
                log_request(
                    source="calculator",
                    latency_s=latency_s,
                    prompt=prompt,
                    samples_agreed=None,
                    api_cost_usd=0.0,
                    est_avoided_usd=est_avoided,
                )
            return {
                "answer": calc_answer,
                "source": "calculator",
                "samples_agreed": None,
                "agreed_count": None,
                "total_samples": None,
                "confidence": 1.0,
                "cached": False,
            }

    local = LocalModelSampled()
    local_responses = []
    local_failed = False
    for i in range(N_SAMPLES):
        if verbose:
            print(f"  Asking local model (try {i+1}/{N_SAMPLES})...", file=sys.stderr)
        try:
            r = local(prompt)
            local_responses.append(r)
        except RuntimeError as exc:
            local_failed = True
            if verbose:
                print(f"  [FALLBACK] Local model unavailable ({exc}); escalating straight to API...", file=sys.stderr)
            break

    replies = [r["text"] if isinstance(r, dict) else str(r) for r in local_responses]

    # WHY (Failure Mode 2): Discard ungrounded replies that hallucinate numbers not in the prompt
    grounded_replies = [r for r in replies if is_grounded(prompt, r)]

    candidates = [extract_candidate_answer(r, prompt) for r in grounded_replies]
    candidates = [c for c in candidates if c is not None]
    agree = (not local_failed) and len(candidates) >= 2 and len(set(candidates)) == 1

    candidate_counts: dict[str, int] = {}
    for cand in candidates:
        candidate_counts[cand] = candidate_counts.get(cand, 0) + 1
    total_samples = len(local_responses)
    agreed_count = max(candidate_counts.values()) if candidate_counts else 0
    confidence = round(agreed_count / total_samples, 4) if total_samples > 0 else 0.0

    if agree:
        latency_s = time.perf_counter() - t0
        if verbose:
            print(f"  [LOCAL] Grounded samples agreed. Using local answer, no API call.", file=sys.stderr)
        first_r = local_responses[0] if local_responses and isinstance(local_responses[0], dict) else {}
        tok_in = first_r.get("tokens_in", 0)
        tok_out = first_r.get("tokens_out", 0)
        est_avoided = calculate_cost(tok_in, tok_out)
        cache_answer(
            prompt=prompt,
            answer=grounded_replies[0],
            source="local",
            samples_agreed=True,
            agreed_count=agreed_count,
            total_samples=total_samples,
            confidence=confidence,
            est_avoided_usd=est_avoided,
        )
        if log:
            log_request(
                source="local",
                latency_s=latency_s,
                prompt=prompt,
                samples_agreed=True,
                api_cost_usd=0.0,
                est_avoided_usd=est_avoided,
            )
        return {
            "answer": grounded_replies[0],
            "source": "local",
            "samples_agreed": True,
            "agreed_count": agreed_count,
            "total_samples": total_samples,
            "confidence": confidence,
            "cached": False,
        }
    else:
        if verbose and not local_failed:
            print(f"  [ESCALATE] Samples disagreed or ungrounded, asking the API model...", file=sys.stderr)
        try:
            api = APIModel()
            r = api(prompt)
        except (RuntimeError, ValueError) as exc:
            latency_s = time.perf_counter() - t0
            fallback_pool = grounded_replies if grounded_replies else replies
            if fallback_pool:
                counts = {}
                reply_cands = []
                for rep in fallback_pool:
                    cand = extract_candidate_answer(rep, prompt)
                    reply_cands.append((rep, cand))
                    if cand is not None:
                        counts[cand] = counts.get(cand, 0) + 1
                majority_reply = fallback_pool[0]
                if counts:
                    best_cand = max(counts.items(), key=lambda kv: kv[1])[0]
                    for rep, cand in reply_cands:
                        if cand == best_cand:
                            majority_reply = rep
                            break
                if verbose:
                    print(f"  [FALLBACK] API unreachable ({exc}); returning unverified local majority answer.", file=sys.stderr)
                if log:
                    log_request(
                        source="unverified",
                        latency_s=latency_s,
                        prompt=prompt,
                        samples_agreed=False,
                        api_cost_usd=0.0,
                        est_avoided_usd=0.0,
                    )
                return {
                    "answer": majority_reply,
                    "source": "unverified",
                    "samples_agreed": False,
                    "agreed_count": agreed_count,
                    "total_samples": total_samples,
                    "confidence": confidence,
                    "cached": False,
                }

            if log:
                log_request(
                    source="error",
                    latency_s=latency_s,
                    prompt=prompt,
                    samples_agreed=False,
                    api_cost_usd=0.0,
                    est_avoided_usd=0.0,
                )
            return {
                "answer": f"Couldn't reach the API model: {exc}",
                "source": "error",
                "samples_agreed": False,
                "agreed_count": agreed_count,
                "total_samples": total_samples,
                "confidence": 0.0,
                "cached": False,
            }

        latency_s = time.perf_counter() - t0
        samples_agreed_val = None if (local_failed and not local_responses) else False
        api_cost = r.get("est_cost_usd") if isinstance(r, dict) else None
        if api_cost is None and isinstance(r, dict):
            api_cost = calculate_cost(r.get("tokens_in", 0), r.get("tokens_out", 0))
        api_cost_val = float(api_cost or 0.0)
        cache_answer(
            prompt=prompt,
            answer=r["text"],
            source="api",
            samples_agreed=samples_agreed_val,
            agreed_count=agreed_count,
            total_samples=total_samples,
            confidence=confidence,
            est_avoided_usd=api_cost_val,
        )
        if log:
            log_request(
                source="api",
                latency_s=latency_s,
                prompt=prompt,
                samples_agreed=samples_agreed_val,
                api_cost_usd=api_cost_val,
                est_avoided_usd=0.0,
            )
        return {
            "answer": r["text"],
            "source": "api",
            "samples_agreed": samples_agreed_val,
            "agreed_count": agreed_count,
            "total_samples": total_samples,
            "confidence": confidence,
            "cached": False,
        }

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] == "serve":
        import argparse
        import uvicorn

        parser = argparse.ArgumentParser(prog="arbitrust serve", description="Start the Arbitrust HTTP server.")
        parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
        parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
        parsed = parser.parse_args(args[1:])
        uvicorn.run("gateway.server:app", host=parsed.host, port=parsed.port)
        return

    if args and args[0] == "ask":
        args = args[1:]

    if args:
        prompt = " ".join(args)
    else:
        prompt = input("Ask something: ")

    result = ask(prompt)
    print(f"\n[{result['source'].upper()}]")
    print(result["answer"])

if __name__ == "__main__":
    main()

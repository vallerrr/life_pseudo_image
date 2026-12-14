"""Synthetic BCS70: the real files' names, columns, codes and quirks, none of their rows (D49).

BCS70 is ``blind``. This module writes, under a root directory, the same
``UKDA-<SN>-stata/stata/<subdir>/<name>.dta`` files that ``utils.shared_bcs70_variables``
reads, each holding only the columns the dictionary uses. Everything comes from the UKDA
data dictionaries and CLS PDFs, never from data.

It also records, for every image row, static and outcome, the value the dictionary should
recode each raw answer to (``Fixture.expected_rows`` etc.). That record is computed here,
from the raw codes, separately from the dictionary's recodes, so the test compares two
implementations of the same codebook.

**Quirks reproduced:**

* Identifier column ``BCSID`` in some files and ``bcsid`` in others; ids are 7-character
  strings (``B00000X``).
* SPSS names with dots (``meb19.1``, ``c8.3``, ``ha1.1``) written with ``_``, as Stata requires.
* Negative missing codes per column (-1, -2, -3, -7, -8, -9), the age-30 file's positive codes
  (8/9, 98/99), ``BD9PARTP``/``BD10PARTP`` -1 meaning "no partner", age 26/30 height and weight in
  metric or imperial units, the age-10 Malaise on a 0-2301 visual-analogue scale, NS-SEC
  codes 1.1/1.2 and SC91 3.1/3.2.
* Attrition, death and emigration through the response file; a sweep's files hold only its
  productive cases. The activity histories are long, with spells running to ``-6`` (current).

**Not reproduced:** value distributions (plausible, not calibrated), storage types (all
double), value labels, and every column the dictionary does not read.

Run directly to write a copy to look at::

    python tests/fixtures/bcs70_fixture.py [root]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.shared_bcs70_variables import (  # noqa: E402
    FILES,
    IMAGE_ROWS,
    N_SWEEPS,
    OUTCOMES,
    RESPONSE_COLUMNS,
    STATICS,
    SWEEP_AGES,
    SWEEP_OF_AGE,
)

FIXTURE_SEED = 19700405
N_PEOPLE = 900
DEFAULT_ROOT = Path(__file__).with_name("bcs70_fixture")
# Files whose identifier is upper case in the codebook.
UPPER_ID = {"s0_dv", "s5_dv", "s16_dv", "s26_dv", "s30_dv", "s34_dv", "s38_dv", "s42", "s42_dv", "s46"}
# Probability of a productive interview at each sweep, for the living.
P_PRODUCTIVE = (0.95, 0.75, 0.85, 0.65, 0.5, 0.62, 0.55, 0.5, 0.55, 0.5, 0.45)
INTERVIEW_CMC = {26: 1158, 30: 1206, 34: 1254, 38: 1302, 42: 1350, 46: 1398, 51: 1458}
MISSING_RATE = 0.06


@dataclass
class Fixture:
    ids: np.ndarray
    response: pd.DataFrame
    files: dict[str, pd.DataFrame] = field(default_factory=dict)
    expected_rows: np.ndarray | None = None  # (N, rows, sweeps)
    expected_statics: pd.DataFrame | None = None
    expected_outcomes: pd.DataFrame | None = None
    present: np.ndarray | None = None


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class _Builder:
    def __init__(self, n: int, seed: int):
        self.rng = np.random.default_rng(seed)
        self.n = n
        rng = self.rng
        letters = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ"))
        self.ids = np.array([f"B{10000 + i:05d}{letters[i % len(letters)]}" for i in range(n)])
        self.female = rng.random(n) < 0.5
        self.ses = rng.normal(size=n)
        self.zbmi = rng.normal(size=n)
        self.zmal = rng.normal(size=n)
        self.zsmoke = rng.normal(size=n)
        # Response: death at a random sweep for 4%, emigration for 2%, else attrition.
        codes = np.where(rng.random((n, N_SWEEPS)) < np.array(P_PRODUCTIVE), 1.0,
                         rng.choice([0, 2, 3, 4, 6], size=(n, N_SWEEPS)).astype(float))
        die = rng.random(n) < 0.04
        when = rng.integers(1, N_SWEEPS, size=n)
        for i in np.where(die)[0]:
            codes[i, when[i]:] = 8
        emig = (~die) & (rng.random(n) < 0.02)
        for i in np.where(emig)[0]:
            codes[i, when[i]:] = 7
        self.codes = codes
        self.present = codes == 1
        self.rows = np.full((n, len(IMAGE_ROWS), N_SWEEPS), np.nan)
        self.files: dict[str, dict[str, np.ndarray]] = {}

    # -- helpers -----------------------------------------------------------------
    def members(self, age: int) -> np.ndarray:
        return self.present[:, SWEEP_OF_AGE[age]]

    def put(self, key: str, col: str, values: np.ndarray) -> None:
        self.files.setdefault(key, {})[col] = values.astype(float)

    def inject(self, values: np.ndarray, codes: tuple, rate: float = MISSING_RATE) -> tuple[np.ndarray, np.ndarray]:
        """Replace a share of values with missing codes; returns (raw, was_missing)."""
        hit = self.rng.random(values.shape) < rate
        raw = np.where(hit, self.rng.choice(np.array(codes, dtype=float), size=values.shape), values)
        return raw, hit

    def expect(self, row: str, age: int, values: np.ndarray) -> None:
        """Expected recoded values for the members of ``age``'s sweep (others stay NaN)."""
        m = self.members(age)
        self.rows[m, IMAGE_ROWS.index(row), SWEEP_OF_AGE[age]] = values

    def bmi_truth(self, age: int, m: np.ndarray) -> np.ndarray:
        mean = {10: 17.5, 16: 21.0, 26: 24.0, 30: 25.0, 34: 26.0, 42: 27.0, 46: 28.0, 51: 28.5}[age]
        sd = 2.5 if age <= 16 else 4.5
        return np.clip(mean + sd * (0.8 * self.zbmi[m] + 0.6 * self.rng.normal(size=m.sum())), 13, 55)

    def binary_truth(self, latent: np.ndarray, m: np.ndarray, shift: float) -> np.ndarray:
        return (self.rng.random(m.sum()) < _sigmoid(latent[m] + shift)).astype(float)


def build_fixture(n: int = N_PEOPLE, seed: int = FIXTURE_SEED) -> Fixture:
    b = _Builder(n, seed)
    rng = b.rng
    nan = np.nan

    # --- response --------------------------------------------------------------
    sex_raw = np.where(b.female, 2.0, 1.0)
    sex_raw[rng.random(n) < 0.01] = 3  # 3 not known
    response = pd.DataFrame({"bcsid": b.ids, "sex": sex_raw, **{c: b.codes[:, i] for i, c in enumerate(RESPONSE_COLUMNS)}})

    # --- birth ---------------------------------------------------------------------
    m0 = b.members(0)
    k = m0.sum()
    # BD1PSOC 1 single parent not working, 2 other, 3 V .. 8 I; -1 nk.
    psoc = np.clip(np.round(5.5 + 1.2 * b.ses[m0] + rng.normal(0, .5, k)), 3, 8)
    psoc[rng.random(k) < .03] = 1
    psoc[rng.random(k) < .02] = 2
    psoc_raw, psoc_miss = b.inject(psoc, (-1,))
    b.put("s0_dv", "BD1PSOC", psoc_raw)
    rg_birth = {3: 0, 4: 0, 5: 0, 6: 1, 7: 2, 8: 2, 1: 0}
    birth_class = np.array([rg_birth.get(v, nan) for v in psoc_raw])
    b.expect("social_class", 0, birth_class)
    mage = np.round(rng.normal(26, 5, k).clip(15, 45))
    mage_raw, mage_miss = b.inject(mage, (-8,))
    b.put("s0_dv", "BD1MAGE", mage_raw)
    left = np.round(rng.normal(15.5, 1.2, k).clip(11, 25))
    left[rng.random(k) < .01] = 0  # never at school
    left[rng.random(k) < .01] = 97  # not completed
    left_raw, _ = b.inject(left, (-2, -3))
    b.put("s0", "a0009", left_raw)
    msmoke = rng.integers(1, 7, k).astype(float)
    msmoke_raw, _ = b.inject(msmoke, (-3,))
    b.put("s0", "a0043b", msmoke_raw)
    bw = np.round(rng.normal(3300, 500, k).clip(700, 5500))
    bw_raw, _ = b.inject(bw, (-1, -2, -3))
    b.put("s0", "a0278", bw_raw)
    gest = np.round(rng.normal(39.5, 1.6, k).clip(27, 44))
    gest_raw, _ = b.inject(gest, (-2, -3))
    b.put("s0", "a0195b", gest_raw)
    statics = pd.DataFrame(index=pd.Index(b.ids, name="bcsid"), columns=list(STATICS), dtype=float)
    statics["female"] = np.where(sex_raw == 3, nan, (sex_raw == 2).astype(float))
    statics.loc[m0, "birth_class"] = birth_class
    statics.loc[m0, "mother_age"] = np.where(mage_miss, nan, mage_raw)
    statics.loc[m0, "mother_left_school"] = np.where((left_raw >= 10) & (left_raw <= 40), left_raw, nan)
    statics.loc[m0, "maternal_smoking"] = np.where(msmoke_raw >= 4, 1.0, np.where(msmoke_raw >= 1, 0.0, nan))
    statics.loc[m0, "birthweight"] = np.where(bw_raw > 0, bw_raw, nan)
    statics.loc[m0, "gestation"] = np.where(gest_raw > 0, gest_raw, nan)

    # --- childhood: 5, 10, 16 --------------------------------------------------------
    def child_class(age, col, key, extra_codes):
        m = b.members(age)
        cls = np.clip(np.round(3.5 + 1.2 * b.ses[m] + rng.normal(0, .5, m.sum())), 1, 6)
        raw, _ = b.inject(cls, extra_codes)
        b.put(key, col, raw)
        b.expect("social_class", age, np.array([{1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2}.get(v, nan) for v in raw]))

    child_class(5, "BD2SOC", "s5_dv", (-1, 0))
    child_class(10, "bd3psoc", "s10_dv", (-1, -2))
    child_class(16, "BD4PSOC", "s16_dv", (-1, -2, -3, 0))

    def score(age, key, col, lo, hi, codes, row, scale=1.0, latent=None):
        m = b.members(age)
        lat = b.zmal[m] if latent is None else latent[m]
        v = np.round(np.clip((lo + hi) / 2 + (hi - lo) / 6 * (lat + rng.normal(0, .7, m.sum())), lo, hi))
        raw, miss = b.inject(v, codes)
        b.put(key, col, raw)
        b.expect(row, age, np.where(miss, nan, raw * scale))

    score(5, "s5_dv", "BD2MAL", 0, 24, (-1, -2), "parent_malaise", 1 / 24)
    score(10, "s10_dv", "bd3mmal", 0, 2301, (-1, -2), "parent_malaise", 1 / 2301)
    score(16, "s16_dv", "BD4MMAL", 0, 24, (-1, -2), "parent_malaise", 1 / 24)
    score(5, "s5_dv", "BD2RUTT", 0, 38, (-1, -2), "behaviour", scale=1 / 38)
    score(10, "s10_dv", "bd3mrutt", 0, 1900, (-1,), "behaviour", scale=1 / 1900)
    score(16, "s16_dv", "BD4RUTT", 0, 38, (-1, -2), "behaviour", scale=1 / 38)
    for age, col in ((5, "BD2READ"), (10, "bd3read"), (16, "BD4READ")):  # z-scores: negatives are real
        m = b.members(age)
        z = np.round(0.6 * b.ses[m] + rng.normal(0, .8, m.sum()), 2)
        z = np.where(z == -1.0, -0.99, z)  # keep the one missing code unambiguous in the fixture
        raw, miss = b.inject(z, (-1,))
        b.put("s" + str(age) + "_dv", col, raw)
        b.expect("cognition", age, np.where(miss, nan, raw))
    score(16, "s16_dv", "BD4MAL", 0, 22, (-1, -2), "malaise", 1 / 22)

    m5 = b.members(5)
    e220 = rng.choice([1, 2, 3, 4, 5, 6, 7], m5.sum()).astype(float)
    e220_raw, _ = b.inject(e220, (-1, -2, -3, -4))
    b.put("s5_b", "e220", e220_raw)
    b.expect("owner_occupier", 5, np.where(e220_raw <= 0, nan, (e220_raw <= 2).astype(float)))

    m10 = b.members(10)
    k10 = m10.sum()
    d2 = rng.choice([1, 2, 3, 4, 5, 6, 7], k10).astype(float)
    b.put("s10", "d2", d2)  # no missing codes labelled for d2; sysmis would be '.'
    b.expect("owner_occupier", 10, (d2 <= 2).astype(float))
    h = rng.normal(1385, 60, k10).round()  # mm
    w = (b.bmi_truth(10, m10) * (h / 1000) ** 2 * 10).round()  # 0.1 kg
    h_raw, hmiss = b.inject(h, (-8,))
    w_raw, wmiss = b.inject(w, (-8,))
    b.put("s10", "meb17", h_raw)
    b.put("s10", "meb19_1", w_raw)
    b.expect("bmi", 10, np.where(hmiss | wmiss, nan, (w_raw / 10) / (h_raw / 1000) ** 2))
    ben = {}
    for col in ("c8_3", "c8_4", "c8_7", "c8_10"):
        ben[col] = np.where(rng.random(k10) < _sigmoid(-2 - b.ses[m10]), 1.0, 2.0)
        ben[col][rng.random(k10) < .05] = 3
        b.put("s10", col, ben[col])
    stack = np.column_stack(list(ben.values()))
    b.expect("benefits", 10, np.where((stack == 1).any(1), 1.0, np.where((stack == 2).any(1), 0.0, nan)))

    m16 = b.members(16)
    k16 = m16.sum()
    ht = np.round(rng.normal(1.68, .08, k16), 2)
    wt = np.round(b.bmi_truth(16, m16) * ht**2)
    ht_raw, hm = b.inject(ht, (-1, -2))
    wt_raw, wm = b.inject(wt, (-1, -2))
    b.put("s16", "ha1_2", ht_raw)
    b.put("s16", "ha1_1", wt_raw)
    b.expect("bmi", 16, np.where(hm | wm, nan, wt_raw / ht_raw**2))
    gh1 = np.where(b.binary_truth(b.zsmoke, m16, -1.5) == 1, 4.0, rng.choice([1.0, 2.0, 3.0], k16))
    gh1_raw, _ = b.inject(gh1, (-1, -2, -4))
    b.put("s16", "gh1", gh1_raw)
    b.expect("smoker", 16, np.where(gh1_raw < 1, nan, (gh1_raw == 4).astype(float)))

    # --- adult sweeps -------------------------------------------------------------
    def own_malaise(age, key, col, items):
        m = b.members(age)
        v = rng.binomial(items, _sigmoid(-1.8 + b.zmal[m] + rng.normal(0, .5, m.sum()))).astype(float)
        raw, miss = b.inject(v, (-1, -2) if age < 42 else (-8,))
        b.put(key, col, raw)
        b.expect("malaise", age, np.where(miss, nan, raw / items))
        return raw

    own_malaise(26, "s26_dv", "BD5MAL", 24)
    own_malaise(30, "s30_dv", "BD6MAL", 24)
    own_malaise(34, "s34_dv", "BD7MAL", 9)
    own_malaise(42, "s42_dv", "BD9MAL", 9)
    mal46 = own_malaise(46, "s46", "BD10MAL", 9)
    mal51 = own_malaise(51, "s51", "bd11mal", 9)

    # age 26: units
    m26 = b.members(26)
    k26 = m26.sum()
    hm = rng.normal(1.71, .09, k26)
    wk = b.bmi_truth(26, m26) * hm**2
    metric = rng.random(k26) < .5
    neg = np.full(k26, -2.0)
    cm_total = np.round(hm * 100)
    total_in = np.round(hm / 0.0254)
    total_lb = np.round(wk / 0.45359237)
    b.put("s26", "b960436", np.where(metric, cm_total // 100, neg))
    b.put("s26", "b960437", np.where(metric, cm_total % 100, neg))
    b.put("s26", "b960433", np.where(metric, neg, total_in // 12))
    b.put("s26", "b960434", np.where(metric, neg, total_in % 12))
    b.put("s26", "b960443", np.where(metric, np.round(wk), neg))
    b.put("s26", "b960439", np.where(metric, neg, total_lb // 14))
    b.put("s26", "b960441", np.where(metric, neg, total_lb % 14))
    h_exp = np.where(metric, cm_total / 100, (total_in // 12) * .3048 + (total_in % 12) * .0254)
    w_exp = np.where(metric, np.round(wk), ((total_lb // 14) * 14 + total_lb % 14) * 0.45359237)
    gone = rng.random(k26) < MISSING_RATE  # weight not answered
    b.files["s26"]["b960443"] = np.where(gone & metric, -1, b.files["s26"]["b960443"])
    b.files["s26"]["b960439"] = np.where(gone & ~metric, -1, b.files["s26"]["b960439"])
    b.expect("bmi", 26, np.where(gone, nan, w_exp / h_exp**2))
    s26 = rng.choice([1, 2, 3, 4], k26, p=[.4, .15, .15, .3]).astype(float)
    s26_raw, _ = b.inject(s26, (-1, -2, -8))
    b.put("s26", "b960632", s26_raw)
    b.expect("smoker", 26, np.where(s26_raw < 1, nan, (s26_raw >= 3).astype(float)))
    t26 = rng.choice(np.arange(1, 9), k26).astype(float)
    t26_raw, _ = b.inject(t26, (-1, -2, -8))
    b.put("s26", "b960421", t26_raw)
    b.expect("owner_occupier", 26, np.where(t26_raw < 1, nan, (t26_raw <= 2).astype(float)))

    # age 30: positive missing codes
    m30 = b.members(30)
    k30 = m30.sum()
    hm = rng.normal(1.71, .09, k30)
    wk = b.bmi_truth(30, m30) * hm**2
    hunit = rng.choice([1.0, 2.0, 3.0, 8.0, 9.0], k30, p=[.5, .42, .03, .03, .02])
    wunit = rng.choice([1.0, 2.0, 3.0, 8.0, 9.0], k30, p=[.4, .52, .03, .03, .02])
    cm_total = np.round(hm * 100)
    total_in = np.round(hm / 0.0254)
    total_lb = np.round(wk / 0.45359237)
    zero = np.zeros(k30)
    b.put("s30", "height2", hunit)
    b.put("s30", "htmetre2", np.where(hunit == 1, cm_total // 100, zero))
    b.put("s30", "htcms2", np.where(hunit == 1, cm_total % 100, zero))
    b.put("s30", "htfeet2", np.where(hunit == 2, total_in // 12, 99.0))
    b.put("s30", "htinche2", np.where(hunit == 2, total_in % 12, 99.0))
    b.put("s30", "weight2", wunit)
    b.put("s30", "wtkilos2", np.where(wunit == 1, np.round(wk), zero))
    b.put("s30", "wtstone2", np.where(wunit == 2, total_lb // 14, 99.0))
    b.put("s30", "wtpound2", np.where(wunit == 2, total_lb % 14, 99.0))
    h_exp = np.where(hunit == 1, cm_total / 100, np.where(hunit == 2, (total_in // 12) * .3048 + (total_in % 12) * .0254, nan))
    w_exp = np.where(wunit == 1, np.round(wk), np.where(wunit == 2, total_lb * 0.45359237, nan))
    b.expect("bmi", 30, w_exp / h_exp**2)
    sm30 = rng.choice([1.0, 2.0, 3.0, 4.0, 8.0, 9.0], k30, p=[.4, .2, .1, .24, .03, .03])
    b.put("s30", "smoking", sm30)
    b.expect("smoker", 30, np.where(sm30 >= 8, nan, (sm30 >= 3).astype(float)))
    ten30 = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0], k30)
    b.put("s30", "tenure2", ten30)
    b.expect("owner_occupier", 30, np.where(ten30 >= 8, nan, (ten30 <= 3).astype(float)))
    ms30 = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0], k30, p=[.4, .2, .25, .05, .05, .02, .03])
    b.put("s30", "ms", ms30)
    b.expect("partner", 30, np.where(ms30 == 9, nan, (ms30 <= 2).astype(float)))
    slots = np.full((k30, 5), -1.0)  # five mention slots; unused: -1 not applicable
    first = rng.choice([2.0, 3.0, 4.0, 7.0, 8.0, 11.0, 98.0, 99.0], k30, p=[.35, .05, .05, .05, .05, .35, .05, .05])
    slots[:, 0] = first
    second = (first == 2) & (rng.random(k30) < .2)
    slots[second, 1] = 8.0
    for i in range(5):
        b.put("s30", f"bencod{i + 1:02d}", slots[:, i])
    yes = np.isin(slots, (3, 4, 7, 8)).any(1)
    valid = ((slots >= 1) & (slots <= 10)).any(1) | (slots == 11).any(1)
    b.expect("benefits", 30, np.where(yes, 1.0, np.where(valid, 0.0, nan)))
    hinvq = rng.integers(0, 6, k30).astype(float)
    hinvq_raw, hmiss = b.inject(hinvq, (-9,))
    b.put("s30_dv", "HINVQ00", hinvq_raw)
    b.expect("qualification", 30, np.where(hmiss, nan, hinvq_raw))

    # ages 34-51: derived items
    def derived(age, key, col, values, codes, row, recode):
        raw, _ = b.inject(values, codes)
        b.put(key, col, raw)
        if row is not None:
            b.expect(row, age, recode(raw))
        return raw

    for age, key, col in ((34, "s34", "bd7bmi"), (42, "s42_dv", "BD9BMI"), (51, "s51", "bd11bmi")):
        v = np.round(b.bmi_truth(age, b.members(age)), 1)
        derived(age, key, col, v, (-7,) if age == 34 else (-8,), "bmi", lambda r: np.where(r > 0, r, nan))
    m46 = b.members(46)
    k46 = m46.sum()
    mb = np.round(b.bmi_truth(46, m46), 1)
    sb = np.round(mb + rng.normal(-.5, .8, k46), 1)
    mb_raw, mbm = b.inject(mb, (-8,), .2)
    sb_raw, _ = b.inject(sb, (-8,))
    b.put("s46", "BD10MBMI", mb_raw)
    b.put("s46", "BD10BMI", sb_raw)
    b.expect("bmi", 46, np.where(mb_raw > 0, mb_raw, np.where(sb_raw > 0, sb_raw, nan)))

    smoke_derived = lambda r: np.where(r < 0, nan, (r >= 2).astype(float))  # noqa: E731
    smoke_item = lambda r: np.where(r < 1, nan, (r >= 3).astype(float))  # noqa: E731
    for age, key, col, codes, rec, values in (
        (34, "s34", "bd7smoke", (-7,), smoke_derived, np.arange(0, 7)),
        (38, "s38", "bd8smoke", (-8, -1), smoke_derived, np.arange(0, 7)),
        (42, "s42", "B9SMOKIG", (-9, -8, -1), smoke_item, np.arange(1, 5)),
        (46, "s46", "B10SMOKIG", (-9, -8, -1), smoke_item, np.arange(1, 5)),
        (51, "s51", "bd11smoke", (-8, -1), smoke_derived, np.arange(0, 7)),
    ):
        derived(age, key, col, rng.choice(values, b.members(age).sum()).astype(float), codes, "smoker", rec)

    owner = lambda r: np.where(r < 1, nan, (r <= 3).astype(float))  # noqa: E731
    for age, key, col, codes in ((34, "s34", "b7ten2", (-9, -8, -7, -1)), (42, "s42", "B9TEN", (-9, -8, -1)),
                                 (46, "s46", "BD10TENURE", (-8,)), (51, "s51", "bd11tenure", (-8,))):
        derived(age, key, col, rng.choice([1, 2, 3, 4, 5, 7], b.members(age).sum()).astype(float), codes, "owner_occupier", owner)

    nvq = lambda r: np.where(r < 0, nan, r)  # noqa: E731
    for age, key, col, codes in ((34, "s34_dv", "BD7HNVQ", (-1,)), (38, "s38_dv", "BD8HNVQ", (-9, -8, -1)),
                                 (42, "s42_dv", "BD9HNVQ", (-1, -8)), (46, "s46", "BD10HNVQ", (-1, -8))):
        derived(age, key, col, rng.integers(0, 6, b.members(age).sum()).astype(float), codes, "qualification", nvq)
    nvq34 = b.files["s34_dv"]["BD7HNVQ"]
    derived(51, "s51", "bd11hnvq", rng.choice([0, 1, 2, 3, 4, 5, 96], b.members(51).sum()).astype(float), (-8, -1),
            "qualification", lambda r: np.where(r < 0, nan, np.where(r == 96, 0, r)))

    partner_cat = lambda r: np.where(r < 1, nan, (r <= 2).astype(float))  # noqa: E731
    derived(34, "s34", "bd7ms", rng.integers(1, 7, b.members(34).sum()).astype(float), (-7,), "partner", partner_cat)
    derived(38, "s38", "bd8spphh", rng.integers(0, 2, b.members(38).sum()).astype(float), (-8, -1), "partner",
            lambda r: np.where(r < 0, nan, r))
    partp = lambda r: np.where(r == -1, 0.0, np.where(r >= 1, 1.0, nan))  # noqa: E731
    derived(42, "s42_dv", "BD9PARTP", rng.choice([1, 2, 3, -1], b.members(42).sum()).astype(float), (-9, -8), "partner", partp)
    derived(46, "s46", "BD10PARTP", rng.choice([1, 2, 3, -1], b.members(46).sum()).astype(float), (-8,), "partner", partp)
    derived(51, "s51", "bd11cohab", rng.integers(0, 2, b.members(51).sum()).astype(float), (-8,), "partner",
            lambda r: np.where(r < 0, nan, r))

    # benefits 34 (one variable per benefit: its code when received, -1 not), 42, 51 (0/1); 38 left out
    m34 = b.members(34)
    k34 = m34.sum()
    flags34 = {}
    for col, code in (("b7bnco03", 3), ("b7bnco04", 4), ("b7bnco05", 5), ("b7bnco06", 6), ("b7bnco14", 14)):
        flags34[col] = np.where(rng.random(k34) < .08, float(code), -1.0)
    gone = rng.random(k34) < MISSING_RATE
    for col in flags34:
        flags34[col] = np.where(gone, -8.0, flags34[col])
        b.put("s34", col, flags34[col])
    st = np.column_stack(list(flags34.values()))
    b.expect("benefits", 34, np.where((st > 0).any(1), 1.0, np.where((st == -1).any(1), 0.0, nan)))
    for age, key, cols, codes in ((42, "s42", ("B9BENT01", "B9BENT02", "B9BENT03", "B9BENT08"), (-2, -1)),
                                  (51, "s51", ("b11bent01", "b11bent02", "b11bent03", "b11bent08"), (-9, -8, -3, -2, -1))):
        kk = b.members(age).sum()
        gone = rng.random(kk) < MISSING_RATE
        code = rng.choice(np.array(codes, dtype=float), kk)
        vals = []
        for col in cols:
            v = np.where(gone, code, (rng.random(kk) < .07).astype(float))
            b.put(key, col, v)
            vals.append(v)
        st = np.column_stack(vals)
        b.expect("benefits", age, np.where((st == 1).any(1), 1.0, np.where((st == 0).any(1), 0.0, nan)))

    nssec_codes = np.array([1, 1.1, 1.2, 2, 3, 4, 5, 6, 7, 8, 9])
    nssec3 = {1: 2, 1.1: 2, 1.2: 2, 2: 2, 3: 1, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0}
    for age, key, col, codes in ((46, "s46", "BD10CNS8", ()), (51, "s51", "b11cjnss8", (-9, -8, -1))):
        kk = b.members(age).sum()
        v = rng.choice(nssec_codes, kk)
        raw, _ = b.inject(v, codes) if codes else (v, None)
        b.put(key, col, raw)
        b.expect("social_class", age, np.array([nssec3.get(round(x, 1), nan) for x in raw]))

    # --- outcomes at 34, 46, 51 ---------------------------------------------------------
    outcomes = pd.DataFrame(index=pd.Index(b.ids, name="bcsid"), columns=list(OUTCOMES), dtype=float)
    outcomes.loc[m34, "degree_34"] = np.where(nvq34 >= 0, (nvq34 >= 4).astype(float), nan)
    outcomes.loc[m46, "obese_46"] = np.where(mb_raw > 0, (mb_raw >= 30).astype(float), nan)
    a1c = np.round(rng.lognormal(np.log(37), .15, k46))
    a1c_raw, _ = b.inject(a1c, (-9, -8, -1), .2)
    diab = rng.choice([1.0, 2.0], k46, p=[.04, .96])
    diab_raw, _ = b.inject(diab, (-9, -8, -1))
    b.put("s46", "B10HBA1C", a1c_raw)
    b.put("s46", "B10DIABD", diab_raw)
    outcomes.loc[m46, "diabetes_46"] = np.where((diab_raw == 1) | (a1c_raw >= 48), 1.0, np.where(a1c_raw > 0, 0.0, nan))
    sbp = {c: np.round(rng.normal(125, 15, k46)) for c in ("B10BPSYSR2", "B10BPSYSR3")}
    dbp = {c: np.round(rng.normal(80, 10, k46)) for c in ("B10BPDIAR2", "B10BPDIAR3")}
    noread = rng.random(k46) < .15
    for d in (sbp, dbp):
        for c in d:
            d[c] = np.where(noread, -1.0, d[c])
            b.put("s46", c, d[c])
    third_gone = rng.random(k46) < .1  # a missing third reading: the mean is the second alone
    b.files["s46"]["B10BPSYSR3"] = np.where(third_gone & ~noread, -8.0, sbp["B10BPSYSR3"])
    b.files["s46"]["B10BPDIAR3"] = np.where(third_gone & ~noread, -8.0, dbp["B10BPDIAR3"])
    s_mean = np.where(third_gone, sbp["B10BPSYSR2"], (sbp["B10BPSYSR2"] + sbp["B10BPSYSR3"]) / 2)
    d_mean = np.where(third_gone, dbp["B10BPDIAR2"], (dbp["B10BPDIAR2"] + dbp["B10BPDIAR3"]) / 2)
    # Medicines at 46 (long, D60): 0-3 per person; an antihypertensive one (BNF 2.2/2.4/2.5/2.6) makes a case unless
    # it was not used in the last 7 days (B10MEDBIA = 2), even with no reading.
    ids46 = b.ids[m46]
    med_rows, treated = [], np.zeros(k46, dtype=bool)
    for i in range(k46):
        for _ in range(int(rng.integers(0, 4))):
            code = float(rng.choice([202, 204, 205, 206, 101, 403, 407, 212, -8]))
            used = float(rng.choice([1, 1, 1, 2, -8]))
            med_rows.append({"BCSID": ids46[i], "MEDANO": 1.0, "B10MEDBIA": used, "B10MEDBIC": 2.0, "B10DRC4": code})
            treated[i] |= code in (202, 204, 205, 206) and used != 2
    high = ~noread & ((s_mean >= 140) | (d_mean >= 90))
    outcomes.loc[m46, "hypertension_46"] = np.where(high | treated, 1.0, np.where(noread, nan, 0.0))
    outcomes.loc[m46, "malaise_case_46"] = np.where(mal46 >= 0, (mal46 >= 4).astype(float), nan)
    m51 = b.members(51)
    outcomes.loc[m51, "malaise_case_51"] = np.where(mal51 >= 0, (mal51 >= 4).astype(float), nan)
    dis = rng.integers(0, 2, m51.sum()).astype(float)
    dis_raw, _ = b.inject(dis, (-8,))
    b.put("s51", "bd11diseq", dis_raw)
    outcomes.loc[m51, "disabled_51"] = np.where(dis_raw >= 0, dis_raw, nan)

    # --- activity histories (long) -----------------------------------------------------
    act_rows = []
    pw = IMAGE_ROWS.index("paid_work")
    sc = IMAGE_ROWS.index("social_class")
    adult = list(INTERVIEW_CMC)
    for i in range(n):
        seen = [a for a in adult if b.present[i, SWEEP_OF_AGE[a]]]
        if not seen:
            continue
        intcmc = {a: (INTERVIEW_CMC[a] + int(rng.integers(0, 6)) if a in seen else -1) for a in adult}
        latest = max(intcmc[a] for a in seen)
        # One spell per adult interview seen, contiguous: [previous end + 1, this interview + 2].
        start = 1037  # September 1986
        for j, a in enumerate(seen):
            end = intcmc[a] + 2 if j < len(seen) - 1 else -6
            working = rng.random() < _sigmoid(1.2 + .5 * b.ses[i])
            activ = float(rng.choice([1, 2, 3, 21])) if working else float(rng.choice([11, 12, 16, 18, 7]))
            j8 = float(rng.choice(nssec_codes[:-2])) if working and a >= 34 else -1.0
            j91 = float(rng.choice([1, 2, 3.1, 3.2, 4, 5])) if working and a <= 42 else -1.0
            act_rows.append({"bcsid": b.ids[i], "jstcmc": float(start), "jendcmc": float(end), "jactiv": activ,
                             "j8nssec": j8, "j91sc": j91, "lstswcmc": float(latest),
                             **{f"intcmc{s:02d}": float(intcmc[aa]) for aa, s in zip(adult, range(5, 12))}})
            col = SWEEP_OF_AGE[a]
            b.rows[i, pw, col] = 1.0 if working else 0.0
            if working and a <= 42:
                b.rows[i, sc, col] = (nssec3[round(j8, 1)] if j8 > 0 else {1: 2, 2: 2, 3.1: 1, 3.2: 0, 4: 0, 5: 0}[j91])
            start = (end if end > 0 else latest) + 1
    activity = pd.DataFrame(act_rows)

    fixture = Fixture(b.ids, response)
    for key, cols in b.files.items():
        members = {"s0": 0, "s0_dv": 0, "s5_dv": 5, "s5_b": 5, "s10": 10, "s10_dv": 10, "s16": 16, "s16_dv": 16,
                   "s26": 26, "s26_dv": 26, "s30": 30, "s30_dv": 30, "s34": 34, "s34_dv": 34, "s38": 38,
                   "s38_dv": 38, "s42": 42, "s42_dv": 42, "s46": 46, "s51": 51}[key]
        idcol = "BCSID" if key in UPPER_ID else "bcsid"
        fixture.files[key] = pd.DataFrame({idcol: b.ids[b.members(members)], **cols})
    fixture.files["response"] = response
    fixture.files["activity"] = activity
    fixture.files["s46_meds"] = pd.DataFrame(med_rows, columns=["BCSID", "MEDANO", "B10MEDBIA", "B10MEDBIC", "B10DRC4"])
    fixture.expected_rows = b.rows
    fixture.expected_statics = statics
    fixture.expected_outcomes = outcomes
    fixture.present = b.present
    return fixture


def write_fixture(root: Path = DEFAULT_ROOT, fixture: Fixture | None = None) -> Fixture:
    """Write every file under ``root`` at the path the dictionary expects."""
    fixture = build_fixture() if fixture is None else fixture
    for key, frame in fixture.files.items():
        path = FILES[key].path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_stata(path, write_index=False, version=117)
    return fixture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    write_fixture(args.root)
    print(args.root)


if __name__ == "__main__":
    main()

"""The BCS70 dictionary: which file and column feeds each life-image row at each sweep (D49).

BCS70 is ``blind`` (D49). Everything here was written from the UKDA data dictionaries and
the CLS documentation PDFs shipped with each study (``data/bcs70/UKDA-<SN>-stata/mrdoc``),
never from rows. It is tested on the synthetic fixture in
``tests/fixtures/bcs70_fixture.py``. Error messages carry names and counts, never values.

One birth cohort, so the clock is the sweep: ages 0, 5, 10, 16, 26, 30, 34, 38, 42, 46, 51
(``SWEEP_AGES``). Each sweep is its own set of files, joined on ``BCSID`` (a 7-character
string such as ``B00000X``; its column name is ``BCSID`` or ``bcsid`` depending on the file).

A row is a dict ``{sweep age: Cell}``. A cell names a file, the columns it reads, and a
recode that returns floats with NaN for anything not a substantive answer. The UKDA files
code missing answers as negative numbers (-1 not applicable, -8 don't know, -9 refused, ...),
except the age-30 file, which uses positive codes (8/9, 98/99), and a few derived variables
whose "missing" range holds a real answer (``BD9PARTP``/``BD10PARTP`` -1 = no partner in
the household). Those quirks are handled cell by cell below; the codebook entry is quoted
in each recode's comment.

Three rows come from the activity histories (SN 6943), a long file of spells, rather than
from a sweep file: paid work and own social class at the interview month of each adult
sweep (``ACTIVITY_ROWS``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from utils import shared_paths as P

SWEEP_AGES = (0, 5, 10, 16, 26, 30, 34, 38, 42, 46, 51)
N_SWEEPS = len(SWEEP_AGES)
SWEEP_OF_AGE = {age: i for i, age in enumerate(SWEEP_AGES)}
# The response file's outcome columns, one per sweep: outcme01 (birth) .. outcme11 (51).
RESPONSE_COLUMNS = tuple(f"outcme{i + 1:02d}" for i in range(N_SWEEPS))
PRODUCTIVE, DEAD = 1, 8  # outcme codes: 1 productive ... 7 emigrant, 8 dead
# Activity-history sweep numbers (intcmc05 .. intcmc11) for the adult sweeps.
ACTIVITY_SWEEP_OF_AGE = {26: 5, 30: 6, 34: 7, 38: 8, 42: 9, 46: 10, 51: 11}


class BCS70Error(ValueError):
    """A failure whose message carries names and counts, never values."""


# --- files -----------------------------------------------------------------------
@dataclass(frozen=True)
class SourceFile:
    sn: int
    subdir: str  # "stata13" or "stata13_se"
    name: str  # without .dta

    def path(self, root: Path | None = None) -> Path:
        root = P.BCS70_DIR if root is None else root
        return root / f"UKDA-{self.sn}-stata" / "stata" / self.subdir / f"{self.name}.dta"


FILES: dict[str, SourceFile] = {
    "response": SourceFile(5641, "stata13", "bcs70_response_1970-2021"),
    "activity": SourceFile(6943, "stata13", "bcs70_age16-51_activity_histories_long"),
    "s0": SourceFile(2666, "stata13", "bcs7072a"),
    "s0_dv": SourceFile(2666, "stata13", "bcs1derived"),
    "s5_dv": SourceFile(2699, "stata13", "bcs2derived"),
    "s5_b": SourceFile(2699, "stata13", "f699b"),
    "s10": SourceFile(3723, "stata13_se", "sn3723"),
    "s10_dv": SourceFile(3723, "stata13", "bcs3derived"),
    "s16": SourceFile(3535, "stata13_se", "bcs7016x"),
    "s16_dv": SourceFile(3535, "stata13", "bcs4derived"),
    "s26": SourceFile(3833, "stata13", "bcs96x"),
    "s26_dv": SourceFile(3833, "stata13", "bcs5derived"),
    "s30": SourceFile(5558, "stata13_se", "bcs2000"),
    "s30_dv": SourceFile(5558, "stata13_se", "bcs6derived"),
    "s34": SourceFile(5585, "stata13_se", "bcs_2004_followup"),
    "s34_dv": SourceFile(5585, "stata13", "bcs7derived"),
    "s38": SourceFile(6557, "stata13_se", "bcs_2008_followup"),
    "s38_dv": SourceFile(6557, "stata13", "bcs8derived"),
    "s42": SourceFile(7473, "stata13", "bcs70_2012_flatfile"),
    "s42_dv": SourceFile(7473, "stata13", "bcs70_2012_derived"),
    "s46": SourceFile(8547, "stata13", "bcs_age46_main"),
    "s46_meds": SourceFile(8547, "stata13", "bcs_age46_medication"),  # long: one row per medicine (D60)
    "s51": SourceFile(9347, "stata13", "bcs11_age51_main"),
}
ID = "bcsid"  # compared case-insensitively

Recode = Callable[[dict[str, np.ndarray]], np.ndarray]


@dataclass(frozen=True)
class Cell:
    file: str
    columns: tuple[str, ...]
    recode: Recode
    note: str = ""


# --- recode factories --------------------------------------------------------------
def _nan_like(x: np.ndarray) -> np.ndarray:
    return np.full(x.shape, np.nan)


def num(col: str, lo: float, hi: float, scale: float = 1.0) -> Recode:
    """A continuous value; negative codes and anything outside [lo, hi] after scaling are NaN."""

    def f(c: dict[str, np.ndarray]) -> np.ndarray:
        x = c[col].astype(float)
        v = x * scale
        return np.where((x >= 0) & (v >= lo) & (v <= hi), v, np.nan)

    return f


def zscore(col: str, bound: float = 6.0) -> Recode:
    """A standardised score (mean 0): negative values are real. Only the code -1 ("not computed")
    is missing, so a score of exactly -1.00 is lost too (about 0.4% at two decimals)."""

    def f(c: dict[str, np.ndarray]) -> np.ndarray:
        x = c[col].astype(float)
        return np.where((x != -1) & (np.abs(x) <= bound), x, np.nan)

    return f


def cat(col: str, mapping: dict[float, float]) -> Recode:
    """Map codes to values; every other code is NaN. Codes are compared at one decimal (NS-SEC 1.1, SC 3.1)."""

    def f(c: dict[str, np.ndarray]) -> np.ndarray:
        x = np.round(c[col].astype(float), 1)
        out = _nan_like(x)
        for code, value in mapping.items():
            out[x == round(code, 1)] = value
        return out

    return f


def any_flag(cols: tuple[str, ...], yes: Callable[[np.ndarray], np.ndarray],
             no: Callable[[np.ndarray], np.ndarray]) -> Recode:
    """1 if any column says yes; 0 if none does and at least one gives a valid no; else NaN."""

    def f(c: dict[str, np.ndarray]) -> np.ndarray:
        xs = [c[k].astype(float) for k in cols]
        any_yes = np.any([yes(x) for x in xs], axis=0)
        any_no = np.any([no(x) for x in xs], axis=0)
        return np.where(any_yes, 1.0, np.where(any_no, 0.0, np.nan))

    return f


def slots(cols: tuple[str, ...], yes_codes: tuple[float, ...], none_code: float, valid_max: float) -> Recode:
    """Multi-coded mention slots (one benefit code per column): 1 if any slot holds a yes code,
    0 if a valid answer was given (a code in 1..valid_max, including "none"), else NaN."""

    def f(c: dict[str, np.ndarray]) -> np.ndarray:
        xs = np.column_stack([c[k].astype(float) for k in cols])
        any_yes = np.isin(xs, yes_codes).any(axis=1)
        valid = ((xs >= 1) & (xs <= valid_max)).any(axis=1) | (xs == none_code).any(axis=1)
        return np.where(any_yes, 1.0, np.where(valid, 0.0, np.nan))

    return f


def _bmi(weight_kg: np.ndarray, height_m: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        b = weight_kg / height_m**2
    return np.where((height_m > 0.5) & (height_m < 2.3) & (b >= 10) & (b <= 70), b, np.nan)


def bmi_from(weight: Recode, height: Recode) -> Recode:
    return lambda c: _bmi(weight(c), height(c))


def _units_height_26(c):
    # bcs96x [26]: metres + centimetres, or feet + inches; -1/-2/-7/-8 missing; 88 unlabelled.
    m, cm = c["b960436"].astype(float), c["b960437"].astype(float)
    ft, inch = c["b960433"].astype(float), c["b960434"].astype(float)
    metric = np.where((m >= 0) & (cm >= 0) & ((m > 0) | (cm > 0)), np.maximum(m, 0) + np.maximum(cm, 0) / 100, np.nan)
    imperial = np.where((ft > 0) & (inch >= 0) & (inch < 12), ft * 0.3048 + inch * 0.0254, np.nan)
    return np.where(np.isfinite(metric), metric, imperial)


def _units_weight_26(c):
    # bcs96x [26]: kilograms, or stones + pounds; -1/-2/-7/-8 missing; 88 unlabelled.
    kg = c["b960443"].astype(float)
    st, lb = c["b960439"].astype(float), c["b960441"].astype(float)
    imperial = np.where((st > 0) & (lb >= 0) & (lb < 14), (st * 14 + lb) * 0.45359237, np.nan)
    return np.where(kg > 0, kg, imperial)


def _units_height_30(c):
    # bcs2000 [30]: height2 1 metric (htmetre2 + htcms2), 2 imperial (htfeet2 + htinche2);
    # 3 cannot estimate, 8 don't know, 9 not answered; feet/inches 98/99 missing.
    unit = c["height2"].astype(float)
    m, cm = c["htmetre2"].astype(float), c["htcms2"].astype(float)
    ft, inch = c["htfeet2"].astype(float), c["htinche2"].astype(float)
    metric = np.where((m >= 0) & (cm >= 0) & (cm < 100), m + cm / 100, np.nan)
    imperial = np.where((ft > 0) & (ft < 9) & (inch >= 0) & (inch < 12), ft * 0.3048 + inch * 0.0254, np.nan)
    return np.where(unit == 1, metric, np.where(unit == 2, imperial, np.nan))


def _units_weight_30(c):
    # bcs2000 [30]: weight2 1 kilograms (wtkilos2), 2 stones + pounds; 3/8/9 missing; 98/99 missing.
    unit = c["weight2"].astype(float)
    kg = c["wtkilos2"].astype(float)
    st, lb = c["wtstone2"].astype(float), c["wtpound2"].astype(float)
    imperial = np.where((st > 0) & (st < 60) & (lb >= 0) & (lb < 14), (st * 14 + lb) * 0.45359237, np.nan)
    return np.where(unit == 1, np.where(kg > 0, kg, np.nan), np.where(unit == 2, imperial, np.nan))


def _measured_else_self(measured: str, self_report: str) -> Recode:
    m, s = num(measured, 10, 70), num(self_report, 10, 70)
    return lambda c: np.where(np.isfinite(m(c)), m(c), s(c))


def _positive(x: np.ndarray) -> np.ndarray:
    return x > 0


def _is_value(v: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda x: x == v




# Social class in three levels: 2 professional/managerial, 1 intermediate, 0 manual/routine
# (or not working at all: a single parent not working, NS-SEC 8 never worked / long-term
# unemployed). Students, "other" and unclassifiable are NaN.
RG_BIRTH = {3: 0, 4: 0, 5: 0, 6: 1, 7: 2, 8: 2, 1: 0}  # BD1PSOC: 1 single parent not working .. 8 I
RG_CHILD = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2}  # BD2SOC, bd3psoc, BD4PSOC: 1 V .. 6 I; 0 student
SC91 = {1: 2, 2: 2, 3.1: 1, 3.2: 0, 4: 0, 5: 0}  # j91sc; 6 others NaN
NSSEC8 = {1: 2, 1.1: 2, 1.2: 2, 2: 2, 3: 1, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0}  # 9 not stated NaN
OWNER = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0}  # own outright, mortgage, shared ownership


# --- the rows -------------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    name: str
    domain: str
    cells: dict[int, Cell] = field(default_factory=dict)
    notes: str = ""

    @property
    def ages(self) -> tuple[int, ...]:
        return tuple(sorted(self.cells))


def _smoker(col: str, current: tuple, not_current: tuple) -> Recode:
    return cat(col, {**{k: 1 for k in current}, **{k: 0 for k in not_current}})


ROWS: tuple[Row, ...] = (
    Row("bmi", "health", {
        10: Cell("s10", ("meb19.1", "meb17"), bmi_from(num("meb19.1", 10, 150, 0.1), num("meb17", 0.6, 2.2, 0.001)),
                 "weight in 0.1 kg, height in mm; -8 out of range"),
        16: Cell("s16", ("ha1.1", "ha1.2"), bmi_from(num("ha1.1", 20, 200), num("ha1.2", 1.0, 2.2)), "self-reported"),
        26: Cell("s26", ("b960433", "b960434", "b960436", "b960437", "b960439", "b960441", "b960443"),
                 lambda c: _bmi(_units_weight_26(c), _units_height_26(c)), "self-reported, metric or imperial"),
        30: Cell("s30", ("height2", "htmetre2", "htcms2", "htfeet2", "htinche2", "weight2", "wtkilos2", "wtstone2", "wtpound2"),
                 lambda c: _bmi(_units_weight_30(c), _units_height_30(c)), "self-reported; positive missing codes"),
        34: Cell("s34", ("bd7bmi",), num("bd7bmi", 10, 70), "derived, self-reported"),
        42: Cell("s42_dv", ("BD9BMI",), num("BD9BMI", 10, 70), "derived, self-reported"),
        46: Cell("s46", ("BD10MBMI", "BD10BMI"), _measured_else_self("BD10MBMI", "BD10BMI"), "nurse-measured, else self-reported"),
        51: Cell("s51", ("bd11bmi",), num("bd11bmi", 10, 70), "self-reported; top-coded 18.5 / 50"),
    }, "No weight at 5; nothing at 38 (telephone survey)."),
    Row("malaise", "mental", {
        16: Cell("s16_dv", ("BD4MAL",), num("BD4MAL", 0, 1, 1 / 22), "22 items"),
        26: Cell("s26_dv", ("BD5MAL",), num("BD5MAL", 0, 1, 1 / 24), "24 items"),
        30: Cell("s30_dv", ("BD6MAL",), num("BD6MAL", 0, 1, 1 / 24), "24 items"),
        34: Cell("s34_dv", ("BD7MAL",), num("BD7MAL", 0, 1, 1 / 9), "9 items"),
        42: Cell("s42_dv", ("BD9MAL",), num("BD9MAL", 0, 1, 1 / 9), "9 items"),
        46: Cell("s46", ("BD10MAL",), num("BD10MAL", 0, 1, 1 / 9), "9 items"),
        51: Cell("s51", ("bd11mal",), num("bd11mal", 0, 1, 1 / 9), "9 items"),
    }, "The cohort member's own Malaise score as the share of items endorsed; caseness is 8+ of 24, 4+ of 9."),
    Row("parent_malaise", "family", {
        5: Cell("s5_dv", ("BD2MAL",), num("BD2MAL", 0, 1, 1 / 24), "24 items, yes/no"),
        10: Cell("s10_dv", ("bd3mmal",), num("bd3mmal", 0, 1, 1 / 2301), "23 visual-analogue items 0-100 + 1 yes/no"),
        16: Cell("s16_dv", ("BD4MMAL",), num("BD4MMAL", 0, 1, 1 / 24), "24 items, yes/no"),
    }, "The mother's (parent's) own distress. Age 10 is a different instrument: a share of its maximum, not of items."),
    Row("behaviour", "child", {
        5: Cell("s5_dv", ("BD2RUTT",), num("BD2RUTT", 0, 1, 1 / 38), "19 items scored 0-2"),
        10: Cell("s10_dv", ("bd3mrutt",), num("bd3mrutt", 0, 1, 1 / 1900), "19 visual-analogue items 0-100"),
        16: Cell("s16_dv", ("BD4RUTT",), num("BD4RUTT", 0, 1, 1 / 38), "19 items scored 0-2"),
    }, "Parent-rated Rutter total as a share of its maximum (the 1975/1980/1986 derived-variable guides), "
       "so the window benchmark's 0-16 mean is not driven by the age-10 visual-analogue scale."),
    Row("cognition", "child", {
        5: Cell("s5_dv", ("BD2READ",), zscore("BD2READ"), "EPVT, standardised (z)"),
        10: Cell("s10_dv", ("bd3read",), zscore("bd3read"), "Edinburgh Reading Test, standardised (z)"),
        16: Cell("s16_dv", ("BD4READ",), zscore("BD4READ"), "vocabulary test, standardised (z)"),
    }, "Different tests at each age, each a z-score within the sweep; negative values are real."),
    Row("smoker", "health", {
        16: Cell("s16", ("gh1",), _smoker("gh1", (4,), (1, 2, 3)), "1+ cigarette a week"),
        26: Cell("s26", ("b960632",), _smoker("b960632", (3, 4), (1, 2))),
        30: Cell("s30", ("smoking",), _smoker("smoking", (3, 4), (1, 2)), "8/9 missing"),
        34: Cell("s34", ("bd7smoke",), _smoker("bd7smoke", (2, 3, 4, 5, 6), (0, 1))),
        38: Cell("s38", ("bd8smoke",), _smoker("bd8smoke", (2, 3, 4, 5, 6), (0, 1))),
        42: Cell("s42", ("B9SMOKIG",), _smoker("B9SMOKIG", (3, 4), (1, 2))),
        46: Cell("s46", ("B10SMOKIG",), _smoker("B10SMOKIG", (3, 4), (1, 2))),
        51: Cell("s51", ("bd11smoke",), _smoker("bd11smoke", (2, 3, 4, 5, 6), (0, 1))),
    }, "Current smoker, occasional or daily."),
    Row("social_class", "ses", {
        0: Cell("s0_dv", ("BD1PSOC",), cat("BD1PSOC", RG_BIRTH), "parents' RG class"),
        5: Cell("s5_dv", ("BD2SOC",), cat("BD2SOC", RG_CHILD), "parents' RG class"),
        10: Cell("s10_dv", ("bd3psoc",), cat("bd3psoc", RG_CHILD), "parents' RG class"),
        16: Cell("s16_dv", ("BD4PSOC",), cat("BD4PSOC", RG_CHILD), "parents' RG class"),
        46: Cell("s46", ("BD10CNS8",), cat("BD10CNS8", NSSEC8), "own NS-SEC, current job"),
        51: Cell("s51", ("b11cjnss8",), cat("b11cjnss8", NSSEC8), "own NS-SEC, current job"),
    }, "Three levels (2 professional/managerial, 1 intermediate, 0 manual/routine or not working). "
       "Parents' class to 16, own class from 26; 26-42 come from the activity histories."),
    Row("owner_occupier", "ses", {
        5: Cell("s5_b", ("e220",), cat("e220", {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}), "family home"),
        10: Cell("s10", ("d2",), cat("d2", {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}), "family home"),
        26: Cell("s26", ("b960421",), cat("b960421", {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}),
                 "6/7 living with parents = not owner"),
        30: Cell("s30", ("tenure2",), cat("tenure2", {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0}), "8/9 missing"),
        34: Cell("s34", ("b7ten2",), cat("b7ten2", OWNER)),
        42: Cell("s42", ("B9TEN",), cat("B9TEN", OWNER)),
        46: Cell("s46", ("BD10TENURE",), cat("BD10TENURE", OWNER)),
        51: Cell("s51", ("bd11tenure",), cat("bd11tenure", OWNER)),
    }, "Own outright, with a mortgage, or shared ownership. Not asked at 16; not found at 38."),
    Row("benefits", "ses", {
        10: Cell("s10", ("c8.3", "c8.4", "c8.7", "c8.10"), any_flag(("c8.3", "c8.4", "c8.7", "c8.10"), _is_value(1), _is_value(2)),
                 "family: income supplement, supplementary, sickness or unemployment benefit (1 yes, 2 no, 3 not known)"),
        30: Cell("s30", tuple(f"bencod{i:02d}" for i in range(1, 6)),
                 slots(tuple(f"bencod{i:02d}" for i in range(1, 6)), (3, 4, 7, 8), 11, 10),
                 "CM or partner: JSA, income support, council tax or housing benefit (mention slots)"),
        34: Cell("s34", ("b7bnco03", "b7bnco04", "b7bnco05", "b7bnco06", "b7bnco14"),
                 any_flag(("b7bnco03", "b7bnco04", "b7bnco05", "b7bnco06", "b7bnco14"), _positive, _is_value(-1)),
                 "JSA, income support, council tax, housing, severe disablement; one variable per benefit, "
                 "holding that benefit's code when received and -1 ('not applicable - none') when not"),
        42: Cell("s42", ("B9BENT01", "B9BENT02", "B9BENT03", "B9BENT08"),
                 any_flag(("B9BENT01", "B9BENT02", "B9BENT03", "B9BENT08"), _is_value(1), _is_value(0)),
                 "JSA, income support, sickness/disability/ESA, housing or council tax"),
        51: Cell("s51", ("b11bent01", "b11bent02", "b11bent03", "b11bent08"),
                 any_flag(("b11bent01", "b11bent02", "b11bent03", "b11bent08"), _is_value(1), _is_value(0)),
                 "JSA, income support, sickness/disability, housing or council tax"),
    }, "An out-of-work or means-tested benefit (not child benefit, tax credits or pensions). No detail at 46; at 38 only income support or \"other state benefits\" (43% yes), not comparable, left out."),
    Row("qualification", "education", {
        30: Cell("s30_dv", ("HINVQ00",), num("HINVQ00", 0, 5)),
        34: Cell("s34_dv", ("BD7HNVQ",), num("BD7HNVQ", 0, 5)),
        38: Cell("s38_dv", ("BD8HNVQ",), num("BD8HNVQ", 0, 5)),
        42: Cell("s42_dv", ("BD9HNVQ",), num("BD9HNVQ", 0, 5)),
        46: Cell("s46", ("BD10HNVQ",), num("BD10HNVQ", 0, 5)),
        51: Cell("s51", ("bd11hnvq",), cat("bd11hnvq", {96: 0, 0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
                 "96 no qualification and 0 entry level both 0"),
    }, "Highest NVQ level (academic or vocational) up to that sweep, 0-5; 4+ is degree level."),
    Row("partner", "family", {
        30: Cell("s30", ("ms",), cat("ms", {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0}), "married or cohabiting; 9 missing"),
        34: Cell("s34", ("bd7ms",), cat("bd7ms", {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0}), "de facto status"),
        38: Cell("s38", ("bd8spphh",), cat("bd8spphh", {1: 1, 0: 0})),
        42: Cell("s42_dv", ("BD9PARTP",), cat("BD9PARTP", {1: 1, 2: 1, 3: 1, -1: 0}), "-1 = no partner in household (a real answer)"),
        46: Cell("s46", ("BD10PARTP",), cat("BD10PARTP", {1: 1, 2: 1, 3: 1, -1: 0}), "-1 = no partner in household (a real answer)"),
        51: Cell("s51", ("bd11cohab",), cat("bd11cohab", {1: 1, 0: 0})),
    }, "Lives with a spouse or partner. At 26 only legal status and 'in a relationship' are asked; left out."),
)
ROW_NAMES = tuple(r.name for r in ROWS)

# Paid work and own class at 26-42 come from the activity histories (SN 6943): the spell
# covering the interview month. jactiv 1-6, 8-10 work, 21 maternity leave; 7 unpaid work
# is not paid. Class of that job: NS-SEC 8 (j8nssec, sweeps 7-10) else SC 1991 (j91sc, 5-9).
PAID_WORK = (1, 2, 3, 4, 5, 6, 8, 9, 10, 21)
ACTIVITY_ROWS = {"paid_work": ("work", tuple(ACTIVITY_SWEEP_OF_AGE)), "social_class": ("ses", (26, 30, 34, 38, 42))}
ACTIVITY_COLUMNS = ("jstcmc", "jendcmc", "jactiv", "j8nssec", "j91sc", "lstswcmc") + tuple(
    f"intcmc{s:02d}" for s in ACTIVITY_SWEEP_OF_AGE.values())
IMAGE_ROWS = ROW_NAMES + ("paid_work",)  # the image's row order

# Medicines at 46 (SN 8547, long; D60): one row per medicine, coded by BNF subchapter (B10DRC4). Antihypertensive:
# 2.2 diuretics, 2.4 beta-blockers, 2.5 hypertension and heart failure, 2.6 nitrates and calcium-channel blockers
# (the subchapter does not split 2.6.1 from 2.6.2). A medicine counts unless it was "not used in the last 7 days"
# (B10MEDBIA = 2). The per-person flag is a derived column of the s46 frame, never read from a file.
ANTIHYPERTENSIVE_BNF = (202, 204, 205, 206)
MEDICATION_COLUMNS = ("b10drc4", "b10medbia")
BP_MEDICATION = "BP_MEDICATION"
DERIVED_COLUMNS = {"s46": (BP_MEDICATION,)}

# --- statics -------------------------------------------------------------------------
STATICS: dict[str, Cell] = {
    "female": Cell("response", ("sex",), cat("sex", {1: 0, 2: 1}), "birth sex; 3 not known"),
    "birth_class": Cell("s0_dv", ("BD1PSOC",), cat("BD1PSOC", RG_BIRTH)),
    "mother_age": Cell("s0_dv", ("BD1MAGE",), num("BD1MAGE", 12, 55), "-8 no information"),
    "mother_left_school": Cell("s0", ("a0009",), num("a0009", 10, 40), "0 never at school, 97 not completed: NaN"),
    "maternal_smoking": Cell("s0", ("a0043b",), cat("a0043b", {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1}),
                             "smoked through pregnancy (any amount)"),
    "birthweight": Cell("s0", ("a0278",), num("a0278", 400, 6500), "grams"),
    "gestation": Cell("s0", ("a0195b",), num("a0195b", 20, 45), "weeks; 27 = 27 or fewer"),
}

# --- outcomes (cells only; eligibility is the counts report's) ---------------------------
def _mean_of(cols: tuple[str, ...], lo: float, hi: float) -> Callable[[dict[str, np.ndarray]], np.ndarray]:
    def f(c):
        xs = np.column_stack([num(k, lo, hi)(c) for k in cols])
        with np.errstate(invalid="ignore"):
            n = np.isfinite(xs).sum(axis=1)
            return np.where(n > 0, np.nansum(xs, axis=1) / np.maximum(n, 1), np.nan)
    return f


_SBP = _mean_of(("B10BPSYSR2", "B10BPSYSR3"), 60, 260)
_DBP = _mean_of(("B10BPDIAR2", "B10BPDIAR3"), 30, 160)


def _hypertension(c):
    """A case: mean of readings 2-3 at 140+ systolic or 90+ diastolic, or an antihypertensive medicine (D60)."""
    s, d = _SBP(c), _DBP(c)
    measured = np.isfinite(s) & np.isfinite(d)
    high = measured & ((s >= 140) | (d >= 90))
    treated = c[BP_MEDICATION] == 1
    return np.where(high | treated, 1.0, np.where(measured & (c[BP_MEDICATION] == 0), 0.0, np.nan))


def _diabetes(c):
    a = num("B10HBA1C", 10, 200)(c)
    told = c["B10DIABD"].astype(float) == 1
    return np.where(told | (a >= 48), 1.0, np.where(np.isfinite(a), 0.0, np.nan))


OUTCOMES: dict[str, Cell] = {
    "obese_46": Cell("s46", ("BD10MBMI",), lambda c: np.where(np.isfinite(v := num("BD10MBMI", 10, 70)(c)), (v >= 30).astype(float), np.nan),
                     "nurse-measured BMI 30+"),
    "diabetes_46": Cell("s46", ("B10HBA1C", "B10DIABD"), _diabetes, "HbA1c 48+ mmol/mol or doctor-diagnosed"),
    "hypertension_46": Cell("s46", ("B10BPSYSR2", "B10BPSYSR3", "B10BPDIAR2", "B10BPDIAR3", BP_MEDICATION),
                            _hypertension, "mean of readings 2-3: systolic 140+ or diastolic 90+, or antihypertensive "
                                           "medication (D60)"),
    "malaise_case_46": Cell("s46", ("BD10MAL",), lambda c: np.where(np.isfinite(v := num("BD10MAL", 0, 9)(c)), (v >= 4).astype(float), np.nan)),
    "malaise_case_51": Cell("s51", ("bd11mal",), lambda c: np.where(np.isfinite(v := num("bd11mal", 0, 9)(c)), (v >= 4).astype(float), np.nan)),
    "disabled_51": Cell("s51", ("bd11diseq",), cat("bd11diseq", {0: 0, 1: 1}), "Equality Act definition"),
    "degree_34": Cell("s34_dv", ("BD7HNVQ",), lambda c: np.where(np.isfinite(v := num("BD7HNVQ", 0, 5)(c)), (v >= 4).astype(float), np.nan),
                      "NVQ 4+ by 34"),
}

# --- reading -------------------------------------------------------------------------------
def norm(name: str) -> str:
    """Column names compared lowercase with "." as "_": SPSS names such as ``meb19.1`` are not legal in Stata."""
    return name.lower().replace(".", "_")


def required_columns() -> dict[str, list[str]]:
    """File key -> columns read from it (normalised by ``norm``), the identifier first."""
    need: dict[str, set[str]] = {"response": {"sex", *RESPONSE_COLUMNS}, "activity": set(ACTIVITY_COLUMNS),
                                 "s46_meds": set(MEDICATION_COLUMNS)}
    cells = [c for r in ROWS for c in r.cells.values()] + list(STATICS.values()) + list(OUTCOMES.values())
    for cell in cells:
        derived = {norm(k) for k in DERIVED_COLUMNS.get(cell.file, ())}
        need.setdefault(cell.file, set()).update(norm(k) for k in cell.columns if norm(k) not in derived)
    return {f: [ID] + sorted(cols) for f, cols in need.items()}


def _file_columns(path: Path) -> list[str]:
    with pd.read_stata(path, iterator=True) as reader:
        return list(reader.variable_labels())  # keys are the column names, in order


def read_file(key: str, columns: list[str], root: Path | None = None) -> pd.DataFrame:
    """Read the named columns of one file, matched by ``norm``; ``bcsid`` stripped and upper-cased."""
    path = FILES[key].path(root)
    if not path.exists():
        raise BCS70Error(f"{key}: file not found: SN {FILES[key].sn} {FILES[key].subdir}/{FILES[key].name}.dta")
    actual = {norm(c): c for c in _file_columns(path)}
    missing = [c for c in columns if c not in actual]
    if missing:
        raise BCS70Error(f"{key}: {len(missing)} column(s) missing: {', '.join(missing)}")
    frame = pd.read_stata(path, columns=[actual[c] for c in columns], convert_categoricals=False,
                          convert_missing=False, preserve_dtypes=False)
    frame.columns = [norm(c) for c in frame.columns]
    frame[ID] = frame[ID].astype(str).str.strip().str.upper()
    return frame


def _cell_values(cell: Cell, frame: pd.DataFrame) -> np.ndarray:
    cols = {k: frame[norm(k)].to_numpy(dtype=float) for k in cell.columns}
    return cell.recode(cols)


@dataclass
class BCS70Table:
    """Everything the dictionary yields, aligned on ``ids`` (the response file's people)."""

    ids: np.ndarray
    rows: np.ndarray  # (N, len(IMAGE_ROWS), N_SWEEPS), NaN where unobserved
    present: np.ndarray  # (N, N_SWEEPS) bool: productive in that sweep (response file)
    dead_by: np.ndarray  # (N, N_SWEEPS) bool: recorded dead at or before that sweep
    statics: pd.DataFrame
    outcomes: pd.DataFrame
    in_file: pd.DataFrame = field(default_factory=pd.DataFrame)  # (N, files) bool: has a row in that file


def _activity_rows(frame: pd.DataFrame, index: pd.Index) -> dict[str, np.ndarray]:
    """Paid work and job class at each adult sweep's interview month, per person in ``index``."""
    out = {name: np.full((len(index), N_SWEEPS), np.nan) for name in ACTIVITY_ROWS}
    if frame.empty:
        return out
    pos = index.get_indexer(frame[ID])
    keep = pos >= 0
    f = frame.loc[keep]
    pos = pos[keep]
    start = f["jstcmc"].to_numpy(float)
    end = f["jendcmc"].to_numpy(float)
    latest = f["lstswcmc"].to_numpy(float)
    end = np.where(end == -6, latest, end)  # -6: still current at the most recent sweep
    activ = f["jactiv"].to_numpy(float)
    nssec = cat("j8nssec", NSSEC8)({"j8nssec": f["j8nssec"].to_numpy(float)})
    sc91 = cat("j91sc", SC91)({"j91sc": f["j91sc"].to_numpy(float)})
    job_class = np.where(np.isfinite(nssec), nssec, sc91)
    valid = (start > 0) & (end > 0) & (activ > 0)
    paid = np.isin(activ, PAID_WORK)
    for age, s in ACTIVITY_SWEEP_OF_AGE.items():
        t = f[f"intcmc{s:02d}"].to_numpy(float)
        cover = valid & (t > 0) & (start <= t) & (t <= end)
        j = SWEEP_OF_AGE[age]
        status = pd.DataFrame({"p": pos[cover], "paid": paid[cover].astype(float)}).groupby("p")["paid"].max()
        out["paid_work"][status.index.to_numpy(), j] = status.to_numpy()
        if age in ACTIVITY_ROWS["social_class"][1]:
            cls = pd.DataFrame({"p": pos[cover & paid], "c": job_class[cover & paid]}).dropna().groupby("p")["c"].max()
            out["social_class"][cls.index.to_numpy(), j] = cls.to_numpy()
    return out


def _bp_medication(frame: pd.DataFrame, index: pd.Index, in_sweep: np.ndarray) -> np.ndarray:
    """1 if any of a person's medicines at 46 is antihypertensive (``ANTIHYPERTENSIVE_BNF``) and not reported unused
    in the last 7 days, 0 for everyone else in the age-46 file (no medicines, or none of these), NaN outside it."""
    code = frame["b10drc4"].to_numpy(float)
    used = frame["b10medbia"].to_numpy(float) != 2
    hits = frame.loc[np.isin(code, ANTIHYPERTENSIVE_BNF) & used, ID]
    flag = index.isin(hits).astype(float)
    return np.where(in_sweep, flag, np.nan)


def build_table(root: Path | None = None) -> BCS70Table:
    """Read every file the dictionary names and return the aligned table. Reads rows: blind source."""
    need = required_columns()
    frames = {key: read_file(key, cols, root) for key, cols in need.items()}
    response = frames.pop("response").drop_duplicates(ID).set_index(ID)
    index = response.index
    n = len(index)
    outcome_codes = response[list(RESPONSE_COLUMNS)].to_numpy(float)
    present = outcome_codes == PRODUCTIVE
    dead_by = np.maximum.accumulate(outcome_codes == DEAD, axis=1)

    activity = frames.pop("activity")
    medication = frames.pop("s46_meds")
    by_file = {}
    for key, frame in frames.items():
        dup = int(frame[ID].duplicated().sum())
        if dup:
            raise BCS70Error(f"{key}: {dup} duplicated identifiers in a one-row-per-person file")
        by_file[key] = frame.set_index(ID).reindex(index)
    in_file = pd.DataFrame({k: index.isin(frames[k][ID]) for k in frames}, index=index)
    by_file["s46"][norm(BP_MEDICATION)] = _bp_medication(medication, by_file["s46"].index, in_file["s46"].to_numpy())

    rows = np.full((n, len(IMAGE_ROWS), N_SWEEPS), np.nan)
    for r, row in enumerate(ROWS):
        for age, cell in row.cells.items():
            rows[:, r, SWEEP_OF_AGE[age]] = _cell_values(cell, by_file[cell.file])
    act = _activity_rows(activity, index)
    rows[:, IMAGE_ROWS.index("paid_work"), :] = act["paid_work"]
    sc = IMAGE_ROWS.index("social_class")
    from_activity = np.isnan(rows[:, sc, :]) & np.isfinite(act["social_class"])
    rows[:, sc, :] = np.where(from_activity, act["social_class"], rows[:, sc, :])

    by_file["response"] = response
    statics = pd.DataFrame({name: _cell_values(cell, by_file[cell.file]) for name, cell in STATICS.items()}, index=index)
    outcomes = pd.DataFrame({name: _cell_values(cell, by_file[cell.file]) for name, cell in OUTCOMES.items()}, index=index)
    return BCS70Table(index.to_numpy(), rows, present, dead_by, statics, outcomes, in_file)

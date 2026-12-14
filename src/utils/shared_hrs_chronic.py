"""HRS binary outcomes at a given age: one label and one life image per person (D23, D25).

The task: does a person have chronic condition ``c`` by age ``A``, read from their life
image at ages 50 to ``A``? It is built so that every person is looked at the same way:

* **Status.** Everyone kept has a responding interview in the *status bin*, the two-year
  bin holding age ``A``; the label is RAND's "ever had" flag (``RwHIBPE`` ...) at that
  interview, the later one if two fall in the bin. Cases include people who already had
  the condition when they entered the panel: the task is prevalence by ``A``, and what
  happened after a diagnosis stays in the image (the user's choice, 2026-10-25).
* **Image.** The 12 channels of ``shared_hrs_ingest`` over bins ``1 .. status_bin - 1``
  only, so the image is the same width for everyone and the status interview's own
  answers are not in it.

Why not "ever diagnosed during follow-up"? Then people seen to older ages have more
interviews in which to report a condition, and a classifier -- and its activation map --
learns *how long someone was observed*. Requiring an interview at one age for everyone
removes that difference. What remains is survivorship: people who died before ``A`` are
not in the data, and the report counts nobody for them.

**Death** (D25) uses the same status interview and image; the label is death within
``death_horizon_years`` of that interview (``RADAGE_M``). A control must be *known* alive
at the horizon: a later death date beyond it, a later interview at or past it, or a later
wave recorded "alive, not interviewed" (``RwIWSTAT = 4``) at least a year past it by the
wave's nominal year (a non-respondent has no interview date). Anyone else's vital status
at the horizon is unknown and they are left out, counted in the report.

The channel transforms, missing codes and age clock are ``shared_hrs_ingest``'s, so the
images here and the hazard pipeline's agree cell for cell.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from utils.shared_hrs_ingest import (
    ALL_WAVES,
    AGE_AT_FIRST_BIN,
    N_BINS,
    RESPONDED,
    YEARS_PER_BIN,
    HRSIngestError,
    RandFrame,
    _channel_array,
    _delta,
    _first_true,
    _last_true,
    _pick,
    _wave_matrix,
    age_bin,
    required_columns,
)
from utils.shared_hrs_variables import CHANNEL_SETS, STATIC_SETS, channel_domains, static_columns, static_matrix

# RAND "R ever had ..." [425-436]: 0.No / 1.Yes in waves 1-16, no item missing codes.
CONDITIONS = {
    "hibpe": "high blood pressure",
    "diabe": "diabetes",
    "cancre": "cancer",
    "lunge": "lung disease",
    "hearte": "heart problems",
    "stroke": "stroke",
    "psyche": "psychiatric problems",
    "arthre": "arthritis",
}
DEATH = "death"
# New depression (D48): CES-D under CESD_CUT at the
# status interview, and CESD_CUT or more at the next wave's interview. RwCESD [335], 0-8, waves 2+.
DEPRESSION = "depression"
CESD_CUT = 4
# New diabetes (D60), the incident version a trajectory claim needs (D41): no diabetes (RwDIABE 0) at the status
# interview, and a first "yes" at any of the next NEW_DIABETES_WAVES waves' interviews (about 6 years). A control
# answered "no" at the last of them: RwDIABE is "ever had", so that "no" covers the waves between. A status
# interview with fewer waves left in the file is too late; anyone not answering at the window's last wave without
# an earlier "yes" (died, not interviewed) is unknown and left out, as for new depression.
NEW_DIABETES = "new_diabe"
NEW_DIABETES_WAVES = 3

@dataclass(frozen=True)
class StatusLabel:
    """A 0/1 label read at the status interview from a RAND column that is not one of the
    eight "ever had" flags (2026-12-01): ``value >= threshold`` is a case, only in ``waves``. With
    ``ever``, a case at a wave is anyone at or over the threshold at that wave or any earlier one."""

    label: str
    stem: str
    waves: tuple[int, ...]
    threshold: float = 1.0
    ever: bool = False


# Labelled at the status interview like the conditions, but asked in fewer waves (V2 codebook):
# * dementia: RwDEMENE, "ever reported dementia", waves 10-16 [584, 601-602]. RAND sets it to 1
#   when Alzheimer's is reported (the dementia question is then skipped), so it covers both. Before
#   wave 10 HRS asked about "memory-related disease" (RwMEMRYE, 4-9), a different question; not used.
# * adl: EVER any difficulty with at least one of five ADLs, RwADL5A >= 1 (bathing, dressing,
#   eating, bed, walking across a room), at the status interview or any earlier one, at any age,
#   waves 2-16 [1247, 1251]. RwADL5A itself is a current state that can go back to 0; the user
#   chose "ever", like the conditions (2026-12-01). ADL6A adds toileting but is missing in wave
#   2H, so ADL5A is used. The status interview must still have answered it.
STATUS_LABELS = {
    "dementia": StatusLabel("dementia or Alzheimer's (ever reported)", "r{w}demene", tuple(range(10, 17))),
    "adl": StatusLabel("ever any ADL difficulty (ADL5A 1+)", "r{w}adl5a", tuple(range(2, 17)), ever=True),
}
# Everything the builder can label: the conditions, death within a horizon, new depression,
# and the status labels.
OUTCOMES = (*CONDITIONS, DEATH, DEPRESSION, NEW_DIABETES, *STATUS_LABELS)
# The outcomes read at the status interview from one RAND column: label text by code.
STATUS_OUTCOMES = {**CONDITIONS, **{k: v.label for k, v in STATUS_LABELS.items()}}
ALIVE_NOT_INTERVIEWED = 4  # RwIWSTAT [75]
DIED = (5, 6)  # RwIWSTAT [75]: died this wave / died in an earlier wave
CESD_WAVES = tuple(w for w in ALL_WAVES if w >= 2)


def condition_stem(condition: str) -> str:
    return f"r{{w}}{condition}"


def chronic_columns(conditions: tuple[str, ...] | list[str] = OUTCOMES, channel_set: str = "extended") -> list[str]:
    """Every column the datasets read: the channels' and ingestion's (with ``RADAGE_M``), the static
    covariates', and the conditions'. The extended set includes the core's, so it reads everything."""
    columns = list(required_columns(CHANNEL_SETS[channel_set]))
    columns += [c for c in static_columns() if c not in columns]
    for condition in [c for c in conditions if c not in (DEATH, DEPRESSION)]:
        stem, waves = _status_source("diabe" if condition == NEW_DIABETES else condition)
        columns += [c for c in (stem.format(w=w) for w in waves) if c not in columns]
    if DEPRESSION in conditions:
        columns += [c for c in (f"r{w}cesd" for w in CESD_WAVES) if c not in columns]
    return columns


def _status_source(condition: str) -> tuple[str, tuple[int, ...]]:
    """The column stem and waves of a status-interview outcome."""
    if condition in STATUS_LABELS:
        return STATUS_LABELS[condition].stem, STATUS_LABELS[condition].waves
    return condition_stem(condition), ALL_WAVES


def status_matrix(frame: RandFrame, condition: str) -> np.ndarray:
    """(n, waves) 0/1 label of a status-interview outcome, NaN where not asked or missing."""
    stem, waves = _status_source(condition)
    spec = STATUS_LABELS.get(condition)
    threshold = spec.threshold if spec else 1.0
    columns = []
    for w in ALL_WAVES:
        if w in waves:
            values = frame.values[stem.format(w=w)].to_numpy().astype(float)
            columns.append(np.where(np.isnan(values), np.nan, (values >= threshold).astype(float)))
        else:
            columns.append(np.full(frame.n, np.nan))
    matrix = np.column_stack(columns)
    if spec and spec.ever:  # a "yes" carries forward to every later answered wave
        so_far = np.maximum.accumulate(np.nan_to_num(matrix, nan=0.0), axis=1)
        matrix = np.where(np.isnan(matrix), np.nan, so_far)
    return matrix


def _cesd_matrix(frame: RandFrame) -> np.ndarray:
    """(n, waves) CES-D score, NaN in wave 1 (not asked on this scale) and wherever missing."""
    return np.column_stack([frame.values[f"r{w}cesd"].to_numpy() if w in CESD_WAVES else np.full(frame.n, np.nan)
                            for w in ALL_WAVES])


def nominal_wave_year(wave: int) -> int:
    """The calendar year a wave is named for (1992, 1994, ...); AHEAD's 2-3 ran a year earlier."""
    return 1992 + 2 * (wave - 1)


def bin_ages(status_bin: int) -> tuple[int, int]:
    """The ages ``[lo, hi)`` a bin covers."""
    lo = AGE_AT_FIRST_BIN + YEARS_PER_BIN * (status_bin - 1)
    return lo, lo + YEARS_PER_BIN


@dataclass(frozen=True)
class ChronicDataset:
    """One condition at one status bin. Per-person arrays never leave the machine."""

    X: np.ndarray  # (n, C, K) raw channel values, NaN unobserved; K = status_bin - 1
    M: np.ndarray  # (n, C, K) observed
    Delta: np.ndarray  # (n, C, K) bins since last observation
    static: np.ndarray  # (n, P) raw static covariates, NaN where unknown
    static_names: tuple[str, ...]
    channel_names: tuple[str, ...]
    channel_domains: tuple[str, ...]  # stream (core) or domain (extended) of each row
    y: np.ndarray  # (n,) 0/1: condition by the status interview
    household: np.ndarray  # (n,) HHID, for grouping folds
    condition: str  # a condition code or "death"
    status_bin: int
    report: dict[str, Any]  # raw counts: suppress through SecureReport before writing
    label_age: np.ndarray | None = None  # (n,) age in years at the label interview; canvas design only
    bin_ages: np.ndarray | None = None  # (K,) age at each image column, when not the HRS clock (BCS70 sweeps, D49)

    @property
    def n(self) -> int:
        return len(self.y)


def build_chronic_dataset(
    frame: RandFrame, condition: str, status_bin: int, death_horizon_years: int = 10,
    channel_set: str = "core", static_set: str = "core", image_through_status: bool = False,
    death_full_follow_up: bool = False,
) -> ChronicDataset:
    """One outcome at one status bin. The image is ages 50 up to the status bin, or up to and
    including the status interview when ``image_through_status`` (sound only when the label comes
    after that interview: death, new depression; ignored for a condition). ``death_full_follow_up`` keeps only status
    interviews at least the horizon before the last wave, so survivors are not lost to short
    follow-up while deaths are kept (D48)."""
    if condition not in OUTCOMES:
        raise HRSIngestError(f"outcome must be one of {list(OUTCOMES)}, got {condition!r}")
    # A condition is labelled AT the status interview, so that interview never enters its image
    # (it would hold the answer); only the outcomes that come after it can see it (D48).
    image_through_status = image_through_status and condition in (DEATH, DEPRESSION, NEW_DIABETES)
    if not 2 <= status_bin <= N_BINS:
        raise HRSIngestError(f"status_bin must be in 2..{N_BINS}, got {status_bin}")
    channels = CHANNEL_SETS[channel_set]
    channel_names = tuple(c.name for c in channels)
    needed = chronic_columns([condition], channel_set)
    if static_set == "core":  # the core statics need none of the extended columns
        needed = [c for c in needed if c not in static_columns() or c in ("rabyear", "ragender")]
    absent = [c for c in needed if c not in frame.values.columns]
    if absent:
        raise HRSIngestError(f"{len(absent)} required column(s) absent: {', '.join(absent[:10])}")

    n_file = frame.n
    iwstat = _wave_matrix(frame, "r{w}iwstat")
    age_m = _wave_matrix(frame, "r{w}agem_e")
    usable = (iwstat == RESPONDED) & ~np.isnan(age_m)
    bins = age_bin(age_m)
    birth_year = frame.values["rabyear"].to_numpy()
    sex = frame.values["ragender"].to_numpy()
    before = usable & (bins >= 1) & (bins < status_bin)
    wave_index = np.arange(iwstat.shape[1])[None, :]
    details: dict[str, Any] = {}
    too_late = np.zeros(n_file, dtype=bool)
    depressed_now = np.zeros(n_file, dtype=bool)
    no_next = np.zeros(n_file, dtype=bool)
    diabetic_now = np.zeros(n_file, dtype=bool)
    no_window_end = np.zeros(n_file, dtype=bool)

    if condition == DEATH:
        status_wave = _last_true(usable & (bins == status_bin))
        label, unknown = _death_label(frame, iwstat, age_m, birth_year, status_wave, death_horizon_years)
        # D60: deaths with no RADAGE_M, labelled by the wave that reports them (before D60: unknown)
        details["_undated_deaths"] = (_undated_death_within(frame, iwstat, status_wave, death_horizon_years)
                                      & ~np.isfinite(frame.values["radage_m"].to_numpy()))  # counted once `keep` is known
        title = f"death within {death_horizon_years} years of an interview at"
        if death_full_follow_up:
            last_year = nominal_wave_year(ALL_WAVES[-1])
            status_year = np.array([nominal_wave_year(w) for w in ALL_WAVES])[np.maximum(status_wave, 0)]
            too_late = (status_wave >= 0) & (status_year + death_horizon_years > last_year)
            details["full_follow_up"] = {"last_status_wave_year": last_year - death_horizon_years}
    elif condition == DEPRESSION:
        cesd = np.where(usable, _cesd_matrix(frame), np.nan)
        status_wave = _last_true(usable & (bins == status_bin) & ~np.isnan(cesd))
        depressed_now = (status_wave >= 0) & (_pick(cesd, status_wave) >= CESD_CUT)
        n_waves = iwstat.shape[1]
        next_wave = np.where((status_wave >= 0) & (status_wave + 1 < n_waves), status_wave + 1, -1)
        next_cesd = _pick(cesd, next_wave)
        no_next = np.isnan(next_cesd)
        label = np.where(no_next, np.nan, (next_cesd >= CESD_CUT).astype(float))
        unknown = np.zeros(n_file, dtype=bool)
        title = f"CES-D {CESD_CUT}+ at the next wave's interview, not at the one at"
        next_stat = _pick(iwstat, next_wave)
        at_risk = (status_wave >= 0) & ~depressed_now
        details["next_interview_missing"] = {
            "status_interview_in_the_last_wave": int((at_risk & (next_wave < 0)).sum()),
            "died": int((at_risk & no_next & np.isin(next_stat, DIED)).sum()),
            "alive_not_interviewed": int((at_risk & no_next & (next_stat == ALIVE_NOT_INTERVIEWED)).sum()),
            "interviewed_no_cesd": int((at_risk & no_next & (next_stat == RESPONDED)).sum()),
            "other": int((at_risk & no_next & (next_wave >= 0) & ~np.isin(next_stat, (*DIED, ALIVE_NOT_INTERVIEWED, RESPONDED))).sum()),
        }
        earlier = ((cesd >= CESD_CUT) & (wave_index < status_wave[:, None])).any(axis=1)
        details["_earlier_depression"] = earlier  # split by label below, once `keep` is known
        # The alternative window, counts only: CES-D 4+ at either of the next two waves.
        wave2 = np.where((next_wave >= 0) & (next_wave + 1 < n_waves), next_wave + 1, -1)
        second = _pick(cesd, wave2)
        details["_two_wave"] = (np.fmax(next_cesd, second) >= CESD_CUT, ~np.isnan(next_cesd) & ~np.isnan(second))
    elif condition == NEW_DIABETES:
        status = np.where(usable, status_matrix(frame, "diabe"), np.nan)
        status_wave = _last_true(usable & (bins == status_bin) & ~np.isnan(status))
        diabetic_now = (status_wave >= 0) & (_pick(status, status_wave) == 1)
        n_waves = iwstat.shape[1]
        end_wave = np.where(status_wave >= 0, status_wave + NEW_DIABETES_WAVES, -1)
        too_late = (status_wave >= 0) & (end_wave >= n_waves)
        window = (wave_index > status_wave[:, None]) & (wave_index <= end_wave[:, None])
        reported = (window & (status == 1)).any(axis=1)
        free_at_end = _pick(status, np.where(end_wave < n_waves, end_wave, -1)) == 0
        label = np.where(reported, 1.0, np.where(free_at_end, 0.0, np.nan))
        no_window_end = (status_wave >= 0) & ~too_late & np.isnan(label)
        unknown = np.zeros(n_file, dtype=bool)
        title = f"diabetes first reported within {NEW_DIABETES_WAVES} waves, not at the interview at"
        end_stat = _pick(iwstat, np.where(end_wave < n_waves, end_wave, -1))
        missing = (status_wave >= 0) & ~diabetic_now & no_window_end
        died_in_window = (window & np.isin(iwstat, DIED)).any(axis=1)
        details["window_end_missing"] = {
            "died": int((missing & died_in_window).sum()),
            "alive_not_interviewed": int((missing & ~died_in_window & (end_stat == ALIVE_NOT_INTERVIEWED)).sum()),
            "interviewed_no_answer": int((missing & ~died_in_window & (end_stat == RESPONDED)).sum()),
            "other": int((missing & ~died_in_window
                          & ~np.isin(end_stat, (ALIVE_NOT_INTERVIEWED, RESPONDED))).sum()),
        }
        details["full_follow_up"] = {"window_waves": NEW_DIABETES_WAVES,
                                     "last_status_wave_year": nominal_wave_year(ALL_WAVES[-1 - NEW_DIABETES_WAVES])}
    else:
        status = status_matrix(frame, condition)
        status_wave = _last_true(usable & (bins == status_bin) & ~np.isnan(status))
        label, unknown = _pick(status, status_wave), np.zeros(n_file, dtype=bool)
        title = f"{STATUS_OUTCOMES[condition]} by"
        # Interviewed at the status age, but the question was not asked (or was missing) there:
        # for dementia, a status interview before 2010 (wave 10).
        not_asked = (status_wave < 0) & (usable & (bins == status_bin)).any(axis=1)
        # A control's flag is 0 at the status interview; "ever had" should then be 0 at every
        # earlier wave too. Count where it is not, by the age of the earlier "yes" (2026-11-09).
        earlier_yes = (status == 1) & (np.arange(status.shape[1])[None, :] < status_wave[:, None])
        status_lo_m = 12 * bin_ages(status_bin)[0]
        earlier_yes_where = {
            "before_50": (earlier_yes & (age_m < 12 * AGE_AT_FIRST_BIN)).any(axis=1),
            "in_image_ages": (earlier_yes & (age_m >= 12 * AGE_AT_FIRST_BIN) & (age_m < status_lo_m)).any(axis=1),
            "earlier_in_status_bin": (earlier_yes & (age_m >= status_lo_m)).any(axis=1),
            "age_unknown": (earlier_yes & np.isnan(age_m)).any(axis=1),
            "any": earlier_yes.any(axis=1),
        }
        # A case's first "yes", by age (2026-11-10). A "yes" at the person's first answered
        # interview says only that the diagnosis came before entry; later, that it came since the
        # interview before. Bands: before 50, each 2-year bin from 50, the status bin itself.
        answered_any = ~np.isnan(status)
        first_yes = _first_true(status == 1)
        first_yes_age_m = _pick(age_m, first_yes)
        entered_with_it = (first_yes >= 0) & (first_yes == _first_true(answered_any))
        lo_years = bin_ages(status_bin)[0]
        edges = [(None, AGE_AT_FIRST_BIN)] + [(a, a + YEARS_PER_BIN) for a in range(AGE_AT_FIRST_BIN, lo_years, YEARS_PER_BIN)]
        edges.append((lo_years, None))

        def by_first_yes_age(mask: np.ndarray) -> dict[str, np.ndarray]:
            bands = {}
            for a, b in edges:
                name = f"before_{b}" if a is None else (f"{a}+" if b is None else f"{a}-{b}")
                inside = np.isfinite(first_yes_age_m)
                inside &= True if a is None else first_yes_age_m >= 12 * a
                inside &= True if b is None else first_yes_age_m < 12 * b
                bands[name] = mask & inside
            bands["age_unknown"] = mask & ~np.isfinite(first_yes_age_m)
            return bands

        first_yes_bands = {
            "entered_with_it": by_first_yes_age(entered_with_it),
            "first_reported_in_panel": by_first_yes_age((first_yes >= 0) & ~entered_with_it),
        }

    reasons = {
        **({"status_interview_without_the_question": not_asked} if condition in STATUS_LABELS else {}),
        "no_interview_in_status_bin": status_wave < 0,
        "birth_year_or_sex_missing": np.isnan(birth_year) | np.isnan(sex),
        "no_interview_before_status_bin": ~before.any(axis=1),
        **({"status_interview_too_late_for_full_follow_up": too_late}
           if (condition == DEATH and death_full_follow_up) or condition == NEW_DIABETES else {}),
        "vital_status_unknown_at_horizon": unknown,
        **({"depressed_at_status_interview": depressed_now, "no_cesd_at_next_interview": no_next}
           if condition == DEPRESSION else {}),
        **({"diabetic_at_status_interview": diabetic_now, "no_answer_at_window_end": no_window_end}
           if condition == NEW_DIABETES else {}),
    }
    excluded = np.zeros(n_file, dtype=bool)
    exclusions = {}
    for reason, hit in reasons.items():  # first reason wins, so the counts add up
        exclusions[reason] = int((hit & ~excluded).sum())
        excluded |= hit
    keep = ~excluded

    history = before | (image_through_status & usable & (bins == status_bin) & (wave_index <= status_wave[:, None]))
    K = status_bin if image_through_status else status_bin - 1
    X, code_counts, _ = _channel_array(
        frame, bins, history & keep[:, None], np.full(n_file, K, dtype=np.int16), channels
    )
    X = X[keep][:, :, :K].astype(np.float32)
    M = ~np.isnan(X)
    y = label[keep].astype(np.int8)
    first_bin = np.where(history[keep], bins[keep], N_BINS + 1).min(axis=1)

    static = static_matrix(frame, STATIC_SETS[static_set], _first_true(history), status_wave)[keep]
    if condition == DEATH:  # the kept people only, like every other count here
        details["undated_deaths_labelled"] = int((keep & details.pop("_undated_deaths")).sum())
    if condition == DEPRESSION:
        earlier = details.pop("_earlier_depression")
        either, both_answered = details.pop("_two_wave")
        details["earlier_depression"] = {"cases": int((keep & (label == 1) & earlier).sum()),
                                         "controls": int((keep & (label == 0) & earlier).sum())}
        at_risk = (status_wave >= 0) & ~depressed_now & ~reasons["birth_year_or_sex_missing"] & before.any(axis=1)
        details["two_wave_window"] = {"cases": int((at_risk & either).sum()),
                                      "controls": int((at_risk & ~either & both_answered).sum())}
    report = {
        "condition": condition,
        "label": {DEATH: f"death within {death_horizon_years} years", DEPRESSION: f"CES-D {CESD_CUT}+ at the next wave",
                  NEW_DIABETES: f"diabetes first reported within {NEW_DIABETES_WAVES} waves"}
        .get(condition, STATUS_OUTCOMES.get(condition)),
        "title": title,
        "death_horizon_years": death_horizon_years if condition == DEATH else None,
        "status_bin": status_bin,
        "status_ages": list(bin_ages(status_bin)),
        "image_bins": K,
        "image_through_status": image_through_status,
        "details": details,
        "n_file": n_file,
        "n_kept": int(keep.sum()),
        "excluded": exclusions,
        "cases": int(y.sum()),
        "controls": int((y == 0).sum()),
        "first_observed_bin": np.bincount(first_bin, minlength=K + 1)[1 : K + 1].tolist(),
        "channel_set": channel_set,
        "static_set": static_set,
        "observed_fraction": {name: float(M[:, c].mean()) if M.size else 0.0 for c, name in enumerate(channel_names)},
        "missing_codes": {name: code_counts[c] for c, name in enumerate(channel_names)},
        "static_missing_fraction": {},  # filled below, once the static matrix exists
    }
    if condition in STATUS_OUTCOMES:
        control = keep & (label == 0)
        report["controls_with_earlier_yes"] = {k: int((hit & control).sum()) for k, hit in earlier_yes_where.items()}
        case = keep & (label == 1)
        report["cases_by_first_yes_age"] = {
            group: {band: int((hit & case).sum()) for band, hit in bands.items()} for group, bands in first_yes_bands.items()
        }
    report["static_missing_fraction"] = {
        name: float(np.isnan(static[:, j]).mean()) if len(static) else 0.0 for j, name in enumerate(STATIC_SETS[static_set])
    }
    return ChronicDataset(
        X=X,
        M=M,
        Delta=_delta(M),
        static=static,
        static_names=STATIC_SETS[static_set],
        channel_names=channel_names,
        channel_domains=tuple(channel_domains(channels)),
        y=y,
        household=(frame.values["hhidpn"].to_numpy()[keep] // 1000).astype(np.int64),
        condition=condition,
        status_bin=status_bin,
        report=report,
    )


def _death_label(
    frame: RandFrame, iwstat: np.ndarray, age_m: np.ndarray, birth_year: np.ndarray,
    status_wave: np.ndarray, horizon_years: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(1 = died within the horizon / 0 = known alive at it, NaN otherwise; unknown mask).

    A death without an age (``RADAGE_M`` missing) still counts when the wave that first reports it
    (``RwIWSTAT = 5``) proves it fell inside the horizon (D60): it happened before that wave's fieldwork
    ended, so before 1 January of the wave's nominal year + 2, and the status interview ended no earlier
    than 1 January of its ``RwIWENDY``. At 6 years that takes deaths first reported two waves after the
    status interview; one reported three waves after stays unknown.
    """
    death_m = frame.values["radage_m"].to_numpy()
    horizon_m = _pick(age_m, status_wave) + 12 * horizon_years
    died = np.isfinite(death_m) & (death_m <= horizon_m)
    died |= _undated_death_within(frame, iwstat, status_wave, horizon_years) & ~np.isfinite(death_m)
    later = np.arange(iwstat.shape[1])[None, :] > status_wave[:, None]
    interviewed_past = (iwstat == RESPONDED) & (age_m >= horizon_m[:, None])
    nominal_age_m = (np.array([nominal_wave_year(w) for w in ALL_WAVES])[None, :] - birth_year[:, None]) * 12
    seen_alive_past = (iwstat == ALIVE_NOT_INTERVIEWED) & (nominal_age_m >= horizon_m[:, None] + 12)
    alive = ~died & (
        (np.isfinite(death_m) & (death_m > horizon_m)) | (later & (interviewed_past | seen_alive_past)).any(axis=1)
    )
    label = np.where(died, 1.0, np.where(alive, 0.0, np.nan))
    return label, (status_wave >= 0) & np.isnan(label)


def _undated_death_within(frame: RandFrame, iwstat: np.ndarray, status_wave: np.ndarray,
                          horizon_years: int) -> np.ndarray:
    """True where the first wave after the status interview to report a death (``RwIWSTAT = 5``) proves it
    fell within ``horizon_years`` of that interview, whatever ``RADAGE_M`` says (the caller keeps dated deaths
    on their date)."""
    n_waves = iwstat.shape[1]
    later = np.arange(n_waves)[None, :] > status_wave[:, None]
    reported = later & (iwstat == DIED[0])
    wave = np.where(reported.any(axis=1), reported.argmax(axis=1), -1)
    nominal = np.array([nominal_wave_year(w) for w in ALL_WAVES], dtype=float)
    status_end_year = _pick(_wave_matrix(frame, "r{w}iwendy"), status_wave)
    latest_death_year = np.where(wave >= 0, nominal[np.maximum(wave, 0)] + 2, np.nan)  # exclusive bound
    return (status_wave >= 0) & (wave >= 0) & (latest_death_year - status_end_year <= horizon_years)


# --- the canvas design: counts only (2026-11-09, before a decision) -------------------
# Everyone on one age grid from 50, gray where unobserved, no shared status age. Two labels:
# * a condition, "ever had" at the person's LAST interview that answered it, the image being
#   every interview before that one (step 1; when it started is a later step);
# * death within h years of a LANDMARK interview, the image being every interview before it
#   (D25's known-alive rule). A landmark is any interview with one before it.
# Both need at least one interview before the label interview, as D23 does. Raw counts:
# suppress through SecureReport before writing.
AGE_BANDS = ((50, 60), (60, 70), (70, 80), (80, 90), (90, None))
HISTORY_BANDS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, None))
CANVAS_GRID_AGES = (50, 100)  # the canvas's 2-year bins, plus one for 100+


def _band_name(lo: int, hi: int | None, unit: str = "") -> str:
    return f"{lo}+{unit}" if hi is None else (f"{lo}{unit}" if hi == lo else f"{lo}-{hi}{unit}")


def _by_band(values: np.ndarray, y: np.ndarray, bands, half_open: bool = True) -> dict[str, dict[str, int]]:
    """Head count and cases per band of ``values``; age bands are [lo, hi), count bands [lo, hi]."""
    table = {}
    for lo, hi in bands:
        upper = np.inf if hi is None else hi
        inside = (values >= lo) & ((values < upper) if half_open else (values <= upper))
        table[_band_name(lo, hi)] = {"n": int(inside.sum()), "cases": int(y[inside].sum())}
    return table


def canvas_counts(frame: RandFrame, conditions: list[str] | tuple[str, ...], death_horizons: list[int]) -> dict[str, Any]:
    iwstat = _wave_matrix(frame, "r{w}iwstat")
    age_m = _wave_matrix(frame, "r{w}agem_e")
    usable = (iwstat == RESPONDED) & np.isfinite(age_m) & (age_m >= AGE_AT_FIRST_BIN * 12)
    birth_year = frame.values["rabyear"].to_numpy()
    no_static = np.isnan(birth_year) | np.isnan(frame.values["ragender"].to_numpy())
    before = np.cumsum(usable, axis=1) - usable  # usable interviews before each wave
    age_years = age_m / 12

    lo, hi = CANVAS_GRID_AGES
    grid = {f"{a}-{a + 2}": int((usable & (age_years >= a) & (age_years < a + 2)).any(axis=1).sum()) for a in range(lo, hi, 2)}
    grid[f"{hi}+"] = int((usable & (age_years >= hi)).any(axis=1).sum())
    out: dict[str, Any] = {
        "n_file": frame.n,
        "people_with_an_interview_from_50": int(usable.any(axis=1).sum()),
        "people_with_two_or_more": int((usable.sum(axis=1) >= 2).sum()),
        "people_interviewed_by_age": grid,
        "conditions": {},
        "death_landmark": {},
    }

    for condition in conditions:
        status = _wave_matrix(frame, condition_stem(condition))
        answered = usable & np.isfinite(status)
        label_wave = _last_true(answered)
        reasons = {
            "no_interview_from_50": ~usable.any(axis=1),
            "no_answer_on_the_condition": label_wave < 0,
            "birth_year_or_sex_missing": no_static,
            "one_interview_only": _pick(before, label_wave, fill=0) < 1,
        }
        excluded, exclusions = np.zeros(frame.n, dtype=bool), {}
        for reason, hit in reasons.items():  # first reason wins, so the counts add up
            exclusions[reason] = int((hit & ~excluded).sum())
            excluded |= hit
        keep = ~excluded
        y = (_pick(status, label_wave) == 1)[keep].astype(int)
        at_first = (_pick(status, _first_true(answered)) == 1)[keep]
        out["conditions"][condition] = {
            "kept": int(keep.sum()),
            "cases": int(y.sum()),
            "controls": int((y == 0).sum()),
            "excluded": exclusions,
            "cases_already_at_first_interview": int((at_first & (y == 1)).sum()),
            "cases_first_reported_in_the_panel": int((~at_first & (y == 1)).sum()),
            "by_age_at_label": _by_band(_pick(age_years, label_wave)[keep], y, AGE_BANDS),
            "by_interviews_before_label": _by_band(_pick(before, label_wave, fill=0)[keep], y, HISTORY_BANDS, half_open=False),
        }

    eligible = usable & (before >= 1) & ~no_static[:, None]
    for horizon in death_horizons:
        labels = np.full(iwstat.shape, np.nan)
        for w in range(iwstat.shape[1]):
            landmark = np.where(eligible[:, w], w, -1)
            label, _ = _death_label(frame, iwstat, age_m, birth_year, landmark, horizon)
            labels[:, w] = np.where(eligible[:, w], label, np.nan)
        # A death is known at once, a survivor only once follow-up passes the horizon, so recent
        # landmarks keep their deaths and lose their survivors. `full_follow_up` keeps only landmarks
        # whose wave is at least h years before the last wave, where that does not happen.
        last_year = nominal_wave_year(ALL_WAVES[-1])
        full = np.array([nominal_wave_year(w) + horizon <= last_year for w in ALL_WAVES])[None, :]
        out["death_landmark"][f"{horizon}y"] = {
            "every_landmark": _landmark_counts(labels, eligible, age_years),
            "first_landmark_per_person": _first_landmark_counts(labels, eligible, age_years),
            "full_follow_up": {
                "last_landmark_wave_year": last_year - horizon,
                "every_landmark": _landmark_counts(labels, eligible & full, age_years),
                "first_landmark_per_person": _first_landmark_counts(labels, eligible & full, age_years),
            },
        }
    return out


def _landmark_counts(labels: np.ndarray, eligible: np.ndarray, age_years: np.ndarray) -> dict[str, Any]:
    known = eligible & np.isfinite(labels)
    return {
        "landmarks": int(eligible.sum()),
        "deaths": int((known & (labels == 1)).sum()),
        "known_alive": int((known & (labels == 0)).sum()),
        "vital_status_unknown": int((eligible & ~known).sum()),
        "people": int(known.any(axis=1).sum()),
        "people_who_died": int((known & (labels == 1)).any(axis=1).sum()),
        "by_age_at_landmark": _by_band(age_years[known], (labels[known] == 1).astype(int), AGE_BANDS),
    }


def _first_landmark_counts(labels: np.ndarray, eligible: np.ndarray, age_years: np.ndarray) -> dict[str, Any]:
    first = _first_true(eligible)
    label = np.where(first >= 0, _pick(labels, first), np.nan)
    known = np.isfinite(label)
    y = (label[known] == 1).astype(int)
    return {
        "people_with_a_landmark": int((first >= 0).sum()),
        "deaths": int(y.sum()),
        "known_alive": int((y == 0).sum()),
        "vital_status_unknown": int(((first >= 0) & ~known).sum()),
        "by_age_at_landmark": _by_band(_pick(age_years, first)[known], y, AGE_BANDS),
    }


# --- the canvas design: a test dataset (2026-11-09, not a decision) ---------------------------
CANVAS_BINS = 25  # ages 50-52 ... 96-98, and 98+ in the last bin


def canvas_bin(age_m: np.ndarray, n_bins: int = CANVAS_BINS) -> np.ndarray:
    """1-based 2-year bin from age 50 on the canvas; 0 below 50 or unknown, the last bin open."""
    bins = np.floor((age_m - AGE_AT_FIRST_BIN * 12) / (YEARS_PER_BIN * 12)) + 1
    return np.where(np.isfinite(age_m) & (age_m >= AGE_AT_FIRST_BIN * 12), np.clip(bins, 1, n_bins), 0).astype(np.int16)


def build_canvas_dataset(
    frame: RandFrame, condition: str, channel_set: str = "extended", static_set: str = "extended",
    n_bins: int = CANVAS_BINS,
) -> ChronicDataset:
    """One age grid from 50 for everyone, gray where unobserved; the label is "ever had" at the
    person's last interview that answered it, and the image is EVERY interview at 50+, that one
    and any after it included: recognition, not prediction (the user's choice, 2026-11-09). A
    person needs two or more interviews from 50 (also the user's choice). No image row is the
    condition itself. Age at the label
    interview is a static covariate, after the set's own."""
    if condition not in CONDITIONS:
        raise HRSIngestError(f"the canvas test takes a condition, one of {list(CONDITIONS)}, got {condition!r}")
    channels = CHANNEL_SETS[channel_set]
    needed = chronic_columns([condition], channel_set)
    absent = [c for c in needed if c not in frame.values.columns]
    if absent:
        raise HRSIngestError(f"{len(absent)} required column(s) absent: {', '.join(absent[:10])}")
    n_file = frame.n
    iwstat = _wave_matrix(frame, "r{w}iwstat")
    age_m = _wave_matrix(frame, "r{w}agem_e")
    usable = (iwstat == RESPONDED) & np.isfinite(age_m) & (age_m >= AGE_AT_FIRST_BIN * 12)
    status = _wave_matrix(frame, condition_stem(condition))
    label_wave = _last_true(usable & np.isfinite(status))
    history = usable  # every interview from 50: the image is not cut at the label
    birth_year = frame.values["rabyear"].to_numpy()
    sex = frame.values["ragender"].to_numpy()
    reasons = {
        "no_interview_from_50": ~usable.any(axis=1),
        "no_answer_on_the_condition": label_wave < 0,
        "birth_year_or_sex_missing": np.isnan(birth_year) | np.isnan(sex),
        "one_interview_only": usable.sum(axis=1) < 2,
    }
    excluded, exclusions = np.zeros(n_file, dtype=bool), {}
    for reason, hit in reasons.items():  # first reason wins, so the counts add up
        exclusions[reason] = int((hit & ~excluded).sum())
        excluded |= hit
    keep = ~excluded

    bins = canvas_bin(age_m, n_bins)
    X, code_counts, _ = _channel_array(frame, bins, history & keep[:, None], np.full(n_file, n_bins, dtype=np.int16),
                                       channels, n_bins=n_bins)
    X = X[keep].astype(np.float32)
    M = ~np.isnan(X)
    y = (_pick(status, label_wave) == 1)[keep].astype(np.int8)
    label_age = (_pick(age_m, label_wave) / 12)[keep]
    static_names = (*STATIC_SETS[static_set], "age_at_label")
    static = np.column_stack([static_matrix(frame, STATIC_SETS[static_set], _first_true(history), label_wave)[keep],
                              label_age])
    first_bin = np.where(history[keep], bins[keep], n_bins + 1).min(axis=1)
    report = {
        "condition": condition,
        "label": CONDITIONS[condition],
        "title": f"{CONDITIONS[condition]} by the last interview, every interview in view (canvas test)",
        "death_horizon_years": None,
        "status_bin": None,
        "status_ages": None,
        "image_bins": n_bins,
        "n_file": n_file,
        "n_kept": int(keep.sum()),
        "excluded": exclusions,
        "cases": int(y.sum()),
        "controls": int((y == 0).sum()),
        "first_observed_bin": np.bincount(first_bin, minlength=n_bins + 1)[1 : n_bins + 1].tolist(),
        "channel_set": channel_set,
        "static_set": static_set,
        "observed_fraction": {c.name: float(M[:, i].mean()) if M.size else 0.0 for i, c in enumerate(channels)},
        "missing_codes": {c.name: code_counts[i] for i, c in enumerate(channels)},
        "static_missing_fraction": {name: float(np.isnan(static[:, j]).mean()) if len(static) else 0.0
                                    for j, name in enumerate(static_names)},
        "label_age": _by_band(label_age, y, AGE_BANDS),
    }
    return ChronicDataset(
        X=X, M=M, Delta=_delta(M), static=static, static_names=static_names,
        channel_names=tuple(c.name for c in channels), channel_domains=tuple(channel_domains(channels)),
        y=y, household=(frame.values["hhidpn"].to_numpy()[keep] // 1000).astype(np.int64),
        condition=condition, status_bin=0, report=report, label_age=label_age,
    )


def image_variant(data: ChronicDataset, drop_rows: tuple[str, ...] | list[str] = (), latest_only: bool = False) -> ChronicDataset:
    """``data`` with its image rewritten for every model, the labels, statics and people unchanged
    (so the folds are the same as the unchanged run's). ``drop_rows``: those rows taken out of the
    image altogether. ``latest_only``: each row keeps only the person's latest observed value, in
    its own age bin; every earlier cell turns gray. A test on the canvas design, not a decision."""
    unknown = [r for r in drop_rows if r not in data.channel_names]
    if unknown:
        raise HRSIngestError(f"rows {unknown} are not in the image: {list(data.channel_names)}")
    keep = [c for c, name in enumerate(data.channel_names) if name not in drop_rows]
    X, M = data.X[:, keep, :].copy(), data.M[:, keep, :].copy()
    if latest_only:
        K = M.shape[2]
        last = K - 1 - np.argmax(M[:, :, ::-1], axis=2)  # (n, C): the latest observed bin
        latest = np.arange(K)[None, None, :] == last[:, :, None]
        M &= latest
        X[~M] = np.nan
    return replace(data, X=X, M=M, Delta=_delta(M).astype(data.Delta.dtype),
                   channel_names=tuple(data.channel_names[c] for c in keep),
                   channel_domains=tuple(data.channel_domains[c] for c in keep))

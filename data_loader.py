"""Acquire authentic TLEs and export SGP4-derived reference trajectories.

These are modeled ephemerides from real catalog elements, not measured
telemetry, radar fixes, or an exact physical ground truth. Sparse observations
are noiseless subsamples of the same SGP4 trajectory.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import requests
from sgp4.api import Satrec, SGP4_ERRORS, WGS72
from sgp4.conveniences import sat_epoch_datetime

from orbital_physics import time_grid

STATE_COLUMNS = ["x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms"]


@dataclass(frozen=True)
class TLERecord:
    name: str
    norad_id: int
    line1: str
    line2: str
    source: str
    source_url: str
    fetched_at_utc: str | None = None
    notice: str = ""


# Verbatim historical element records from the upstream SGP4 documentation
# and Vallado verification suite, not invented orbit parameters. Propagate
# around THEIR epochs: never label them as the present-day orbit.
FALLBACK = {
    25544: TLERecord(
        "ISS (ZARYA)", 25544,
        "1 25544U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9991",
        "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
        "historical_fallback", "https://pypi.org/project/sgp4/",
        notice="Historical ISS example, epoch 2019-12-09; offline teaching data."),
    8195: TLERecord(
        "MOLNIYA 2-14", 8195,
        "1 08195U 75081A   06176.33215444  .00000099  00000-0  11873-3 0   813",
        "2 08195  64.1586 279.0717 6877146 264.7651  20.2257  2.00491383225656",
        "historical_fallback",
        "https://raw.githubusercontent.com/brandon-rhodes/python-sgp4/master/sgp4/SGP4-VER.TLE",
        notice="Historical Molniya verification case, epoch 2006-06-25; offline teaching data."),
}


def validate_record(record: TLERecord) -> Satrec:
    for number, line in enumerate((record.line1, record.line2), 1):
        if len(line) != 69 or not line.startswith(f"{number} "):
            raise ValueError(f"TLE line {number} must be exactly 69 fixed-width columns.")
        if int(line[2:7]) != record.norad_id:
            raise ValueError("TLE catalog number does not match the requested satellite.")
        checksum = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68]) % 10
        if not line[68].isdigit() or checksum != int(line[68]):
            raise ValueError(f"Invalid TLE checksum on line {number}.")
    sat = Satrec.twoline2rv(record.line1, record.line2, WGS72)
    if sat.satnum != record.norad_id or not (0 <= sat.ecco < 1) or sat.no_kozai <= 0:
        raise ValueError("Invalid bound-orbit TLE parameters.")
    error, _, _ = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF)
    if error:
        raise ValueError(f"SGP4 initialization failed: {SGP4_ERRORS.get(error, error)}")
    return sat


def parse_tle(text: str, norad_id: int, source_url: str) -> TLERecord:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    for i in range(len(lines)-1):
        if lines[i].startswith("1 ") and lines[i+1].startswith("2 "):
            name = lines[i-1].removeprefix("0 ").strip() if i > 0 else f"NORAD {norad_id}"
            record = TLERecord(name, norad_id, lines[i], lines[i+1], "celestrak_live", source_url,
                               datetime.now(timezone.utc).isoformat())
            validate_record(record)
            return record
    raise ValueError("Response did not contain a valid two-line element set.")


def fetch_tle(norad_id: int, cache_dir: Path, *, offline: bool = False,
              refresh: bool = False) -> TLERecord:
    """Use a six-hour cache, else one bounded request, else cache/fallback.

    --offline deliberately ignores cache for a repeatable historical demo.
    No network retries or scraping. A failed live request is disclosed.
    """
    if offline:
        if norad_id not in FALLBACK:
            raise ValueError(f"No bundled offline TLE for NORAD {norad_id}; choose 8195.")
        validate_record(FALLBACK[norad_id])
        return FALLBACK[norad_id]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir/f"{norad_id}.json"
    cached = None
    if cache_file.exists():
        try:
            cached = TLERecord(**json.loads(cache_file.read_text(encoding="utf-8")))
            validate_record(cached)
            age = (datetime.now(timezone.utc)-datetime.fromisoformat(cached.fetched_at_utc)).total_seconds()
            if not refresh and 0 <= age < 6*3600:
                return replace(cached, source="celestrak_cache", notice="Reused a TLE fetched within six hours.")
        except (ValueError, TypeError, KeyError) as exc:
            warnings.warn(f"Ignoring invalid TLE cache for {norad_id}: {exc}")
            cached = None
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"
    try:
        response = requests.get(url, timeout=(5, 15), headers={"User-Agent": "UniversityOrbitNumerics/1.0"})
        response.raise_for_status()
        record = parse_tle(response.text, norad_id, url)
        cache_file.write_text(json.dumps(asdict(record), indent=2)+"\n", encoding="utf-8")
        return record
    except (requests.RequestException, ValueError) as exc:
        notice = f"Live acquisition failed for {norad_id}: {exc}."
        warnings.warn(notice)
        if cached is not None:
            return replace(cached, source="celestrak_cache_after_failure", notice=notice+" Using cached TLE at its own epoch.")
        if norad_id in FALLBACK:
            return replace(FALLBACK[norad_id], notice=notice+" "+FALLBACK[norad_id].notice)
        raise RuntimeError(notice+" No cached or bundled record is available.") from exc


@dataclass
class Dataset:
    dense: pd.DataFrame
    sparse: pd.DataFrame
    metadata: dict

    @property
    def states(self):
        return self.dense[STATE_COLUMNS].to_numpy()

    @property
    def times(self):
        return self.dense["time_sec"].to_numpy()


def propagate_record(record: TLERecord, *, sample_sec: float = 60,
                     sparse_sec: float = 900, orbits: float = 3) -> Dataset:
    if not np.isfinite(sparse_sec) or sparse_sec < sample_sec or not np.isfinite(orbits) or orbits <= 0:
        raise ValueError("Sparse spacing must be >= sample spacing; orbit count must be positive.")
    if not np.isfinite(sample_sec) or sample_sec <= 0:
        raise ValueError("Sample spacing must be positive and finite.")
    ratio = sparse_sec/sample_sec
    if not np.isclose(ratio, round(ratio), rtol=0, atol=1e-10):
        raise ValueError("Sparse spacing must be an integer multiple of sample spacing.")
    sat = validate_record(record)
    period = 2*np.pi/sat.no_kozai*60
    t = time_grid(orbits*period, sample_sec, cover=True)
    fractions = sat.jdsatepochF+t/86400
    day = np.floor(fractions)
    jd = np.full_like(t, sat.jdsatepoch)+day
    fr = fractions-day
    errors, position, velocity = sat.sgp4_array(jd, fr)
    if np.any(errors):
        bad = np.flatnonzero(errors)
        raise RuntimeError(f"SGP4 failed at t={t[bad[0]]} s: {SGP4_ERRORS.get(int(errors[bad[0]]))}")
    states = np.column_stack((position, velocity))
    if not np.all(np.isfinite(states)):
        raise FloatingPointError("Nonfinite SGP4 ephemeris.")
    dense = pd.DataFrame(np.column_stack((t, states)), columns=["time_sec"]+STATE_COLUMNS)
    indices = np.arange(0, len(t), int(round(ratio)))
    endpoint_added = indices[-1] != len(t)-1
    if endpoint_added:
        indices = np.append(indices, len(t)-1)
    sparse = dense.iloc[indices].reset_index(drop=True)
    epoch = sat_epoch_datetime(sat)
    metadata = {
        **asdict(record), "tle_epoch_utc": epoch.isoformat(),
        "tle_age_days_at_run": (datetime.now(timezone.utc)-epoch).total_seconds()/86400,
        "frame": "TEME", "time_origin": "TLE epoch", "time_system": "UTC",
        "state_units": ["s", "km", "km", "km", "km/s", "km/s", "km/s"],
        "sgp4_gravity_constants": "WGS72", "sgp4_branch": sat.method,
        "reference_kind": "SGP4 modeled ephemeris from real TLE; not measured telemetry",
        "sparse_kind": "Noiseless subsamples, simulated tracking observations",
        "tle_mean_motion_period_sec": period, "tle_eccentricity": sat.ecco,
        "requested_orbits": orbits, "actual_duration_sec": float(t[-1]),
        "covered_mean_motion_orbits": float(t[-1]/period), "sample_sec": sample_sec,
        "sparse_sec": sparse_sec, "dense_rows": len(dense), "sparse_rows": len(sparse),
        "extra_endpoint_in_sparse": bool(endpoint_added),
        "sampling_note": "Dense grid is regular and rounds up to cover all requested orbits; sparse includes the final dense endpoint, so its final gap may be shorter.",
        "tle_sha256": hashlib.sha256((record.line1+"\n"+record.line2).encode()).hexdigest(),
    }
    return Dataset(dense, sparse, metadata)


def build_datasets(output: Path, *, sample_sec: float = 60, sparse_sec: float = 900,
                   orbits: float = 3, offline: bool = False, refresh: bool = False,
                   companion_id: int = 8195) -> dict[str, Dataset]:
    data_dir = output/"data"
    data_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for label, catalog in (("iss", 25544), ("companion", companion_id)):
        record = fetch_tle(catalog, data_dir/"tle_cache", offline=offline, refresh=refresh)
        dataset = propagate_record(record, sample_sec=sample_sec, sparse_sec=sparse_sec, orbits=orbits)
        if label == "iss":
            dense_name, sparse_name = "iss_real_ephemeris.csv", "iss_sparse_telemetry.csv"
        else:
            dense_name, sparse_name = f"sat_{catalog}_ephemeris.csv", f"sat_{catalog}_sparse_tracking.csv"
        dataset.dense.to_csv(data_dir/dense_name, index=False, float_format="%.16g")
        dataset.sparse.to_csv(data_dir/sparse_name, index=False, float_format="%.16g")
        if label == "iss":
            # Identical compatibility filenames from the original assignment.
            dataset.dense.to_csv(data_dir/"real_iss_ephemeris.csv", index=False, float_format="%.16g")
            dataset.sparse.to_csv(data_dir/"sparse_iss_tracking.csv", index=False, float_format="%.16g")
        dataset.metadata["dense_file"] = dense_name
        dataset.metadata["sparse_file"] = sparse_name
        (data_dir/f"{label}_metadata.json").write_text(json.dumps(dataset.metadata, indent=2)+"\n", encoding="utf-8")
        (data_dir/f"{label}_source.tle").write_text(record.name+"\n"+record.line1+"\n"+record.line2+"\n", encoding="utf-8")
        datasets[label] = dataset
    return datasets

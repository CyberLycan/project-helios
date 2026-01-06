"""
Helios CSV → Prometheus (ISO-8859-1 / latin1 enforced)

Behavior:
- Forces ISO-8859-1 (latin1 / cp1252) for reading the CSV.
- Sanitizes header names so no garbage/unicode-mangled metric names get created.
- Logs header sample and chosen columns.
- Keeps synthetic fan estimation logic.
"""

import csv
import os
import re
import time
import codecs
import logging
from typing import List, Dict, Tuple, Optional
from prometheus_client import Gauge, start_http_server

# ---------------- CONFIGURATION ----------------
CSV_PATH      = r"E:\helios-local\hwinfo_log.csv"  # adjust if needed
METRICS_PORT  = 8005
POLL_INTERVAL = 1.0
SAMPLE_LOG_VALUES = 8
ENCODING = "ISO-8859-1"   # <<-- enforced encoding
# ------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("helios-bridge-iso")

# Regex helpers
_UNIT_RE = re.compile(r"\[(.*?)\]")
NON_ALNUM_RE = re.compile(r"[^0-9a-zA-Z_]+")
LEADING_NOT_ALPHA_RE = re.compile(r"^[^a-zA-Z]+")

# Helpful keywords for sanity logging (not required)
_EXPECTED_KEYWORDS = ["cpu", "gpu", "package", "temperature", "power", "load", "fan"]


def sanitize_name(orig: str) -> Tuple[str, str]:
    unit_match = _UNIT_RE.search(orig)
    unit = unit_match.group(1).strip() if unit_match else ""
    name = _UNIT_RE.sub("", orig)
    name = NON_ALNUM_RE.sub("_", name).strip("_").lower()
    if LEADING_NOT_ALPHA_RE.match(name) or not name:
        name = "hwinfo_" + name
    return f"hwinfo_{name}", unit


def parse_csv_header_iso(path: str, delimiter: str = ",") -> List[str]:
    """Parse the first non-empty line from the CSV using ISO-8859-1."""
    with codecs.open(path, "r", encoding=ENCODING, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cols = next(csv.reader([line], delimiter=delimiter))
            # strip quotes/spaces
            return [c.strip().strip('"') for c in cols]
    raise RuntimeError("No header found in CSV (ISO-8859-1).")


def last_nonempty_line_iso(path: str) -> Optional[str]:
    """Return the newest non-empty line (decoded as ISO-8859-1) without loading the whole file."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            block = 4096
            data = b""
            pos = size
            while pos > 0:
                read = min(block, pos)
                pos -= read
                f.seek(pos)
                chunk = f.read(read)
                data = chunk + data
                if b"\n" in data:
                    break
            for raw in reversed(data.splitlines()):
                line = raw.decode(ENCODING, errors="replace").strip()
                if line:
                    return line
    except Exception as e:
        log.debug(f"last_nonempty_line_iso error: {e}")
    return None


def to_float(v: str) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().replace(",", "")
    if not s:
        return None
    try:
        # allow numbers like -12.3e+02, strip stray characters
        return float(re.sub(r"[^\d.\-eE+]", "", s))
    except Exception:
        return None


def build_metrics_map(headers: List[str]) -> Dict[int, Gauge]:
    gauges, used = {}, set()
    if not headers:
        log.error("Empty or missing header — no gauges will be created.")
        return gauges

    for i, col in enumerate(headers):
        # Skip obviously suspicious columns: empty, contains replacement tokens, or mostly control chars
        if not col or "�" in col or sum(1 for ch in col if ord(ch) < 32) > 0:
            log.debug(f"Skipping suspicious header column [{i}]: {repr(col)}")
            continue
        metric, unit = sanitize_name(col)
        base = metric
        c = 1
        while metric in used:
            metric = f"{base}_{c}"
            c += 1
        used.add(metric)
        desc = f"HWiNFO metric '{col}'" + (f" [unit={unit}]" if unit else "")
        gauges[i] = Gauge(metric, desc)
    log.info(f"Created {len(gauges)} gauges from header.")
    return gauges


# Synthetic fans
synthetic_cpu_fan = Gauge("synthetic_cpu_fan_rpm", "Estimated CPU fan speed [RPM]")
synthetic_gpu_fan = Gauge("synthetic_gpu_fan_rpm", "Estimated GPU fan speed [RPM]")


def estimate_fan_rpm(temp, power=None, load=None, base=1100, scale=70):
    if temp is None:
        return base
    rpm = base + (temp - 40) * scale
    if power:
        rpm += power * 5
    if load:
        rpm += load * 4
    return max(base, min(rpm, 5500))


def extract_val(headers, vals, keyword):
    for h, v in zip(headers, vals):
        if keyword.lower() in h.lower():
            val = to_float(v)
            if val is not None:
                return val
    return None


def main():
    log.info("Helios Bridge (ISO-8859-1 enforced) starting…")
    if not os.path.exists(CSV_PATH):
        log.error(f"CSV not found: {CSV_PATH}")
        return

    # Parse header (ISO-8859-1)
    try:
        headers = parse_csv_header_iso(CSV_PATH, delimiter=",")
    except Exception as e:
        log.error(f"Failed to parse header with {ENCODING}: {e}")
        return

    # Quick sanity info
    sample = headers[:SAMPLE_LOG_VALUES]
    found = [k for k in _EXPECTED_KEYWORDS if any(k in c.lower() for c in headers)]
    log.info(f"Using encoding={ENCODING}. Parsed {len(headers)} headers. Example: {sample}")
    log.info(f"Keywords found in header: {found if found else 'none'}")

    gauges = build_metrics_map(headers)
    start_http_server(METRICS_PORT)
    log.info(f"✅ Prometheus endpoint at http://localhost:{METRICS_PORT}/metrics")

    last_cache = None
    while True:
        try:
            line = last_nonempty_line_iso(CSV_PATH)
            if not line or line == last_cache:
                time.sleep(POLL_INTERVAL)
                continue
            last_cache = line
            # decode that single line explicitly using ISO-8859-1 then parse
            vals = next(csv.reader([line], delimiter=","))

            for i, gauge in gauges.items():
                if i < len(vals):
                    val = to_float(vals[i])
                    if val is not None:
                        gauge.set(val)

            cpu_temp  = extract_val(headers, vals, "CPU Package")
            gpu_temp  = extract_val(headers, vals, "GPU Temperature")
            cpu_power = extract_val(headers, vals, "CPU Package Power")
            gpu_load  = extract_val(headers, vals, "GPU Load")

            synthetic_cpu_fan.set(estimate_fan_rpm(cpu_temp, cpu_power))
            synthetic_gpu_fan.set(estimate_fan_rpm(gpu_temp, load=gpu_load))

            time.sleep(POLL_INTERVAL)
        except KeyboardInterrupt:
            log.info("Bridge stopped manually.")
            break
        except Exception as e:
            log.error(f"Main loop error: {e}")
            time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()

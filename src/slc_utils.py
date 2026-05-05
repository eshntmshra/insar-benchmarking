"""
Shared SLC filename/date parsing helpers.
Author: Eshanta Mishra (GitHub: @eshntmshra)
"""

from datetime import datetime
import re
from typing import Optional, Tuple

# Matches YYYYMMDD anywhere in a filename
DATE_TOKEN_RE = re.compile(r"(\d{8})")

# OPERA: OPERA_L2_CSLC-S1_T013-026580-IW2_20260205T...
# Captures (track-burst-iw, date)
OPERA_BURST_RE = re.compile(
    r"OPERA_L2_CSLC-S1_(T\d{3}-\d{6}-IW\d)_(\d{8})T",
    re.IGNORECASE,
)

# GSLC: t013_026580_iw2_20260205.h5
# Captures (track, burst, iw, date)
GSLC_BURST_RE = re.compile(
    r"t(\d{3})_(\d{6})_iw(\d)_(\d{8})\.h5",
    re.IGNORECASE,
)


def parse_date(date_str: str) -> datetime:
    """Convert YYYY-MM-DD or YYYYMMDD to datetime."""
    if "-" in date_str:
        return datetime.strptime(date_str, "%Y-%m-%d")
    return datetime.strptime(date_str, "%Y%m%d")


def extract_date_token(filename: str) -> str:
    """Extract first YYYYMMDD token from a filename."""
    match = DATE_TOKEN_RE.search(str(filename))
    if match:
        return match.group(1)
    raise ValueError(f"Could not extract date from filename: {filename}")


def extract_burst_id(filename: str) -> Optional[str]:
    """
    Extract a unique burst identifier (track-burst-iw) from a filename.
    Works for both OPERA and GSLC naming conventions.
    Returns None if the filename doesn't match either pattern.
    """
    # Try OPERA pattern first
    match = OPERA_BURST_RE.search(filename)
    if match:
        return match.group(1)

    # Try GSLC pattern
    match = GSLC_BURST_RE.match(filename)
    if match:
        return f"T{match.group(1)}-{match.group(2)}-IW{match.group(3)}"

    return None


def extract_date_and_burst(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract (date, burst_id) from a filename.
    Works for both OPERA and GSLC naming conventions.
    Falls back to generic YYYYMMDD extraction for date if no pattern matches.
    """
    burst_id = extract_burst_id(filename)

    # Try OPERA pattern for date
    match = OPERA_BURST_RE.search(filename)
    if match:
        return match.group(2), burst_id

    # Try GSLC pattern for date
    match = GSLC_BURST_RE.match(filename)
    if match:
        return match.group(4), burst_id

    # Fallback: generic date extraction
    try:
        return extract_date_token(filename), burst_id
    except ValueError:
        return None, burst_id

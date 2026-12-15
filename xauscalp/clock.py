"""UTC session helpers."""
from datetime import datetime, timezone


def utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def minute_of_day(ts):
    return int(ts % 86400) // 60


def hhmm_to_min(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def session_of(ts):
    m = minute_of_day(ts)
    if m < 7 * 60:
        return "asia"
    if m < 12 * 60:
        return "london"
    if m < 16 * 60:
        return "ny_overlap"
    if m < 21 * 60 + 55:
        return "ny_late"
    return "rollover"


def day_key(ts):
    return int(ts // 86400)


def fmt(ts):
    return utc(ts).strftime("%a %Y-%m-%d %H:%M:%S")

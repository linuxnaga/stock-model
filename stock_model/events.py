"""Scheduled Fed decisions, inflation (CPI) reports and jobs reports, 1994 to 2027.

`events.csv` was compiled from the Federal Reserve's meeting calendars and the BLS release archives and
schedules. Emergency Fed meetings are left out because nobody could know of them the day before. Three
jobs dates where the BLS archive has a reissue or an accidental early release (July 1997, November 1998,
January 2000) use the planned day. Dates after December 2026 are the published plans: refresh them if
the agencies change them, and extend the file before it runs out in late 2027.
"""

from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

EVENTS = ["fed", "cpi", "jobs"]
# Sessions followed by a closure nobody expected (the 2001 attacks, Hurricane Sandy), with the session
# that was planned next. Using the real one would leak the shock into the forecast made before it.
SURPRISE_CLOSURES = {"2001-09-10": "2001-09-11", "2012-10-26": "2012-10-29"}


class MarketHolidays(AbstractHolidayCalendar):
    """Regular New York Stock Exchange holidays since 2022."""

    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def next_session(day: pd.Timestamp) -> pd.Timestamp:
    return day + pd.offsets.CustomBusinessDay(calendar=MarketHolidays())


def load_events() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).with_name("events.csv"), parse_dates=["date"])


def planned_next(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The session expected to follow each session, as known at that day's close."""
    ahead = sessions[1:].append(pd.DatetimeIndex([next_session(sessions[-1])]))
    ahead = pd.Series(ahead, index=sessions)
    for day, planned in SURPRISE_CLOSURES.items():
        if pd.Timestamp(day) in ahead.index:
            ahead[pd.Timestamp(day)] = pd.Timestamp(planned)
    return pd.DatetimeIndex(ahead)


def event_flags(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """For each session, 1 if the next session is the first to trade on an event, else 0.

    Reports released while the market is closed, as on Good Friday, count for the session after.
    Days outside the range of the event list are missing.
    """
    ahead = planned_next(sessions)
    events = load_events()
    out = pd.DataFrame(index=sessions)
    for event in EVENTS:
        dates = pd.DatetimeIndex(events.loc[events["event"] == event, "date"])
        count = dates.searchsorted(ahead, side="right") - dates.searchsorted(sessions, side="right")
        known = (ahead >= dates[0]) & (ahead <= dates[-1])
        out[event] = pd.Series((count > 0).astype(float), index=sessions).where(known)
    return out


def holiday_flags(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Whether the next session is a usual half day, in the last week of the year, or after a break."""
    ahead = planned_next(sessions)
    month, day, weekday = ahead.month, ahead.day, ahead.day_of_week
    after_thanksgiving = (month == 11) & (weekday == 4) & (day >= 23) & (day <= 29)
    half = after_thanksgiving | ((month == 12) & (day == 24)) | ((month == 7) & (day == 3))
    gap = (ahead - sessions).days
    flags = {
        "half_day": half,
        "year_end": (month == 12) & (day >= 26),
        "after_break": (gap > 3) | ((gap > 1) & (weekday != 0)),
    }
    return pd.DataFrame(flags, index=sessions).astype(float)

"""Plot RDU daily normal high temperatures.

Data is fetched live from NOAA NCEI's Climate Normals API for station
USW00013722 (Raleigh-Durham International Airport), the same normals
published at https://www.weather.gov/rah/rdudailynormals
"""

import socket
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import requests
from skyfield import almanac
from skyfield.api import Loader

NCEI_URL = "https://www.ncei.noaa.gov/access/services/data/v1"

# Daily normals are climatological (keyed by month/day) and don't vary by
# year, but the API needs a real date range. Use a fixed leap year so Feb 29
# is included and parses cleanly.
NORMALS_YEAR = 2008

# Some sandboxes/networks have broken IPv6 connectivity, which makes
# requests hang for a long time before falling back to IPv4. Force IPv4
# resolution so the lookup doesn't stall.
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_only_getaddrinfo(host, *args, **kwargs):
    results = _orig_getaddrinfo(host, *args, **kwargs)
    return [r for r in results if r[0] == socket.AF_INET] or results


socket.getaddrinfo = _ipv4_only_getaddrinfo


def fetch_daily_normal_highs():
    """Fetch the 366-value daily normal high temperature series (deg F) with dates."""
    params = {
        "dataset": "normals-daily",
        "stations": "USW00013722",
        "dataTypes": "DLY-TMAX-NORMAL",
        "format": "json",
        "units": "standard",
        "startDate": f"{NORMALS_YEAR}-01-01",
        "endDate": f"{NORMALS_YEAR}-12-31",
    }
    response = requests.get(NCEI_URL, params=params, timeout=30)
    response.raise_for_status()
    records = response.json()
    records.sort(key=lambda r: r["DATE"])
    dates = [
        datetime.strptime(f"{NORMALS_YEAR}-{r['DATE']}", "%Y-%m-%d").date()
        for r in records
    ]
    values = np.array([float(r["DLY-TMAX-NORMAL"]) for r in records])
    return dates, values


def _find_apsis(ts, earth, sun, year, argfunc):
    """Locate the date and Earth-Sun distance (AU) of a distance extremum (min or max) in `year`.

    `argfunc` is `np.argmin` for perihelion or `np.argmax` for aphelion.
    Uses a coarse daily scan followed by an hourly refinement.
    """
    days = ts.utc(year, 1, range(1, 367))
    coarse_idx = int(argfunc(earth.at(days).observe(sun).distance().au))
    hours = ts.utc(year, 1, coarse_idx + 1, range(-24, 25))
    distances = earth.at(hours).observe(sun).distance().au
    fine_idx = int(argfunc(distances))
    return hours[fine_idx].utc_datetime().date(), distances[fine_idx]


def get_astronomical_events(year):
    """Compute the June solstice, aphelion, and perihelion for `year` using Skyfield.

    Returns the solstice date, and (date, distance_au) pairs for aphelion
    and perihelion.
    """
    load = Loader("/var/data")
    ts = load.timescale()
    eph = load("de421.bsp")

    t0 = ts.utc(year, 1, 1)
    t1 = ts.utc(year, 12, 31)

    t_seasons, y_seasons = almanac.find_discrete(t0, t1, almanac.seasons(eph))
    solstice = next(
        t.utc_datetime().date()
        for t, y in zip(t_seasons, y_seasons)
        if almanac.SEASON_EVENTS[y] == "Summer Solstice"
    )

    # Skyfield has no built-in apsis finder, so locate the days of minimum
    # and maximum Earth-Sun distance with a coarse daily scan, then refine hourly.
    earth, sun = eph["earth"], eph["sun"]
    perihelion = _find_apsis(ts, earth, sun, year, np.argmin)
    aphelion = _find_apsis(ts, earth, sun, year, np.argmax)

    return solstice, aphelion, perihelion


def month_ticks(dates):
    """Return (positions, labels) marking the first day of each month."""
    positions, labels = [], []
    seen_months = set()
    for i, d in enumerate(dates):
        if d.month not in seen_months:
            seen_months.add(d.month)
            positions.append(i + 1)
            labels.append(d.strftime("%b"))
    return positions, labels


def style_axes(ax, dates, values):
    ax.set_facecolor("white")
    ax.set_xlim(1, len(values))
    positions, labels = month_ticks(dates)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="both", labelsize=14)
    ax.yaxis.set_major_formatter(lambda y, _pos: f"{y:.0f}°")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.99,
        0.02,
        "Source: NWS-RAH/NCEI",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        color="grey",
    )


def annotate_peak(ax, dates, values):
    peak_idx = int(np.argmax(values))
    peak_x = peak_idx + 1
    peak_date = dates[peak_idx]
    peak_value = values[peak_idx]

    # Leave headroom above the line so the value callout doesn't collide
    # with the title.
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, max(100, ymax + (ymax - ymin) * 0.1))

    ax.plot(
        [peak_x, peak_x], [ymin, peak_value], linestyle="--", color="grey", linewidth=1
    )

    # Date (bold) and temperature (regular), stacked above the peak.
    ax.annotate(
        f"{peak_date.strftime('%B %-d')}",
        xy=(peak_x, peak_value),
        xytext=(0, 41),
        textcoords="offset points",
        ha="center",
        fontsize=26,
        fontweight="bold",
        color="black",
    )
    ax.annotate(
        f"{peak_value:.1f}°F",
        xy=(peak_x, peak_value),
        xytext=(0, 15),
        textcoords="offset points",
        ha="center",
        fontsize=26,
        fontweight="normal",
        color="black",
    )


AU_TO_MILLION_MILES = 92.955807273

EVENT_FONTSIZE = 20


def annotate_event(
    ax, dates, values, event_date, label, text_xy, anchor="bottom", distance_au=None
):
    """Draw a drop line to `event_date` (matched by month/day) with a smaller, offset callout.

    `anchor` controls where the callout's arrow points: "bottom" (default)
    targets the x-axis at the foot of the drop line, while "line" targets
    the data point itself, for callouts placed above the red line.

    If `distance_au` is given, a smaller line showing the Earth-Sun distance
    (in millions of miles) is drawn above the label.
    """
    idx = next(
        i
        for i, d in enumerate(dates)
        if d.month == event_date.month and d.day == event_date.day
    )
    x = idx + 1
    y = values[idx]
    ymin = ax.get_ylim()[0]

    ax.plot([x, x], [ymin, y], linestyle=":", color="grey", linewidth=1)

    xy = (x, y) if anchor == "line" else (x, ymin)
    va = "bottom" if anchor == "line" else "top"

    if distance_au is not None:
        num_lines = label.count("\n") + 2
        line_height = EVENT_FONTSIZE * 1.2
        gap = 6
        offset = num_lines * line_height + gap if anchor == "line" else gap
        miles = distance_au * AU_TO_MILLION_MILES
        ax.annotate(
            f"{miles:.1f} million miles",
            xy=text_xy,
            xycoords="data",
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=EVENT_FONTSIZE - 6,
            color="grey",
        )

    ax.annotate(
        f"{label}\n{event_date.strftime('%B %-d')}",
        xy=xy,
        xytext=text_xy,
        textcoords="data",
        ha="center",
        va=va,
        fontsize=EVENT_FONTSIZE,
        fontweight="normal",
        color="black",
        arrowprops=dict(arrowstyle="->", color="grey", lw=1),
    )


def make_plot(dates, values, title, filename, year):
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    days = np.arange(1, len(values) + 1)
    ax.plot(days, values, color="red", linewidth=5)
    ax.set_title(title, fontsize=24, pad=20)
    style_axes(ax, dates, values)
    annotate_peak(ax, dates, values)

    solstice, (aphelion_date, aphelion_au), (perihelion_date, perihelion_au) = (
        get_astronomical_events(year)
    )
    annotate_event(ax, dates, values, solstice, "Summer\nSolstice", text_xy=(145, 57))
    annotate_event(
        ax,
        dates,
        values,
        aphelion_date,
        "Aphelion",
        text_xy=(150, 64),
        distance_au=aphelion_au,
    )
    annotate_event(
        ax,
        dates,
        values,
        perihelion_date,
        "Perihelion",
        text_xy=(40, 75),
        anchor="line",
        distance_au=perihelion_au,
    )

    fig.tight_layout()
    fig.savefig(filename, facecolor="white")
    plt.close(fig)


def main(year=2026):
    dates, highs = fetch_daily_normal_highs()

    make_plot(
        dates, highs, "RDU Daily Normal High Temperatures", "rdu_normal_highs.png", year
    )

    print("Saved rdu_normal_highs.png")


if __name__ == "__main__":
    main()

from datetime import date
from unittest.mock import Mock, patch

import numpy as np

import rdu_normal_highs as mod


@patch("rdu_normal_highs.requests.get")
def test_fetch_daily_normal_highs_parses_and_sorts(mock_get):
    mock_response = Mock()
    mock_response.json.return_value = [
        {"DATE": "01-02", "DLY-TMAX-NORMAL": "51.0"},
        {"DATE": "01-01", "DLY-TMAX-NORMAL": "50.6"},
    ]
    mock_get.return_value = mock_response

    dates, values = mod.fetch_daily_normal_highs()

    mock_response.raise_for_status.assert_called_once()
    assert dates == [date(2008, 1, 1), date(2008, 1, 2)]
    assert list(values) == [50.6, 51.0]


@patch("rdu_normal_highs.requests.get")
def test_fetch_daily_normal_highs_uses_expected_params(mock_get):
    mock_response = Mock()
    mock_response.json.return_value = []
    mock_get.return_value = mock_response

    mod.fetch_daily_normal_highs()

    _, kwargs = mock_get.call_args
    params = kwargs["params"]
    assert params["dataset"] == "normals-daily"
    assert params["stations"] == "USW00013722"
    assert params["dataTypes"] == "DLY-TMAX-NORMAL"
    assert params["startDate"] == "2008-01-01"
    assert params["endDate"] == "2008-12-31"


def test_month_ticks_marks_first_of_each_month():
    dates = [date(2008, 1, d) for d in range(1, 32)] + [
        date(2008, 2, d) for d in range(1, 5)
    ]
    positions, labels = mod.month_ticks(dates)
    assert positions == [1, 32]
    assert labels == ["Jan", "Feb"]


def test_annotate_peak_labels_max_value():
    dates = [date(2008, 1, 1), date(2008, 1, 2), date(2008, 1, 3)]
    values = np.array([50.0, 90.4, 60.0])

    fig, ax = mod.plt.subplots()
    mod.annotate_peak(ax, dates, values)

    texts = [t.get_text() for t in ax.texts]
    assert "90.4°F" in texts
    assert any("January 2" in t for t in texts)
    mod.plt.close(fig)


def _full_year_dates_and_values():
    dates = []
    d = date(2008, 1, 1)
    while d.year == 2008:
        dates.append(d)
        d = date.fromordinal(d.toordinal() + 1)
    values = 70 + 20 * np.sin(np.linspace(0, 2 * np.pi, len(dates)))
    return dates, values


def test_annotate_event_draws_drop_line_and_label():
    dates, values = _full_year_dates_and_values()

    fig, ax = mod.plt.subplots()
    ax.plot(range(1, len(values) + 1), values)
    mod.annotate_event(
        ax, dates, values, date(2026, 6, 21), "Summer Solstice", text_xy=(110, 56)
    )

    texts = [t.get_text() for t in ax.texts]
    assert any("Summer Solstice" in t and "June 21" in t for t in texts)
    mod.plt.close(fig)


def test_get_astronomical_events_returns_expected_dates():
    solstice, (aphelion_date, aphelion_au), (perihelion_date, perihelion_au) = (
        mod.get_astronomical_events(2026)
    )

    assert solstice == date(2026, 6, 21)
    assert aphelion_date.month == 7 and aphelion_date.day in range(3, 8)
    assert perihelion_date.month == 1 and perihelion_date.day in range(1, 6)
    assert 1.00 < aphelion_au < 1.02
    assert 0.98 < perihelion_au < 1.00


def test_make_plot_creates_file(tmp_path):
    dates, values = _full_year_dates_and_values()
    out_file = tmp_path / "test_plot.png"

    mod.make_plot(dates, values, "Test Title", str(out_file), 2026)

    assert out_file.exists()
    assert out_file.stat().st_size > 0

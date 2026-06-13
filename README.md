# RDU Daily Normal Highs

This code supports the WRAL story
[Summer heat and Earth's distance from the Sun](https://www.wral.com/weather/summer-heat-and-earths-distance-from-sun-june-2026/).

Plots RDU (Raleigh-Durham International Airport) daily normal high
temperatures, fetched live from NOAA NCEI's Climate Normals API (the same
data published at [weather.gov/rah/rdudailynormals](https://www.weather.gov/rah/rdudailynormals)).

The chart also marks the year's perihelion, aphelion, and Summer Solstice
dates, computed with [Skyfield](https://rhodesmill.org/skyfield/).

![RDU Daily Normal High Temperatures](rdu_normal_highs.png)

## Usage

```bash
python3 rdu_normal_highs.py
```

This saves `rdu_normal_highs.png` to the current directory.

## Tests

```bash
python3 -m pytest
```

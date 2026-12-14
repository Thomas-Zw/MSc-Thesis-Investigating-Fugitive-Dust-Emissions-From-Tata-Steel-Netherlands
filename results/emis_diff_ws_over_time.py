import glob

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from datetime import datetime, timedelta

start_utc = datetime(2020, 9, 12, 6, 0)    # model start in UTC; change if the run started at another time

def with_tick(ticks, value, lo, hi, min_gap):
    """Keep ticks inside [lo, hi], drop ones too close to `value`, add `value`."""
    keep = [t for t in ticks if lo <= t <= hi and abs(t - value) > min_gap]
    return np.sort(np.append(keep, value))

# ------------------------------------------------------------------ settings
RUNS = {                      # label -> glob pattern of the emission files
    "No forcing":  "2020_9_12/tata_steel_per_wind_dep_2020_9_12_threshold/pm10_emission.*",
    "25% forcing": "2020_9_12_ws_25/tata_steel_per_wind_dep_2020_1_2_th_ws/pm10_emission.*",
    "50% forcing": "2020_9_12_ws/tata_steel_per_wind_dep_2020_9_12_th_ws/pm10_emission.*",
}
default_file = "2020_9_12/tata_steel_per_wind_dep_2020_9_12_threshold/tata_steel_nl.default.0000000.nc"
itot = jtot = 600
kmax_emis = 1
L = 10000.0                   # domain size (m)
avg_minutes = 60              # block averaging of the plotted time series (0 = no averaging)
colors     = {"No forcing": "xkcd:purple", "25% forcing": "xkcd:orange", "50% forcing": "xkcd:green"}
linestyles = {"No forcing": "-",         "25% forcing": "--",          "50% forcing": "-."}
# ---------------------------------------------------------------------------

dx, dy = L / itot, L / jtot

# density and thickness of the lowest level (taken from the no-forcing run for all runs)
with xr.open_dataset(default_file, group="default") as g:
    rhoref0 = float(g["rhoref"].values[0])
with xr.open_dataset(default_file) as d:
    dz0 = float(np.diff(d["zh"].values)[0])
print(f"rhoref0 = {rhoref0:.4f} kg/m3, dz0 = {dz0:.3f} m, cell area = {dx * dy:.1f} m2")


def domain_emission(pattern):
    """Whole-domain emission rate (kg/s) at every output time, read file by file."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files match {pattern}")
    times = np.array([int(f.split(".")[-1]) for f in files], dtype=float)
    rate = np.empty(len(files))
    for n, f in enumerate(files):
        field = np.fromfile(f, dtype=np.float32).reshape(kmax_emis, jtot, itot)[0]   # (j, i), kg/kg/s
        rate[n] = field.sum(dtype=np.float64) * rhoref0 * dz0 * dx * dy              # -> kg/s, whole domain
    order = np.argsort(times)
    return times[order], rate[order]


series = {label: domain_emission(pattern) for label, pattern in RUNS.items()}

# integrate every run over the same window, in case the runs differ in length
t_end = min(t[-1] for t, _ in series.values())
if len({t[-1] for t, _ in series.values()}) > 1:
    print(f"Runs differ in length, integrating all up to t = {t_end:.0f} s")

trapz = getattr(np, "trapezoid", None) or np.trapz        # numpy 2 renamed trapz
results = {}
for label, (t, r) in series.items():
    keep = t <= t_end
    total_kg = trapz(r[keep], t[keep])
    duration = t[keep][-1] - t[keep][0]
    results[label] = dict(total_kg=total_kg, mean_rate=total_kg / duration)
    print(f"{label:12s}: {int(keep.sum())} output files, {duration / 3600:.2f} h, "
          f"total = {total_kg:9.2f} kg, mean rate = {total_kg / duration:.5f} kg/s")

# pairwise change in total emission: (comparison - reference) / reference
pairs = [("No forcing", "50% forcing"), ("No forcing", "25% forcing"), ("25% forcing", "50% forcing")]
rows = []
for ref, comp in pairs:
    a, b = results[ref]["total_kg"], results[comp]["total_kg"]
    rows.append({"reference": ref, "comparison": comp,
                 "difference (kg)": b - a, "change (%)": 100 * (b - a) / a})
diff_table = pd.DataFrame(rows)
print("\nChange in total emission (comparison relative to reference):")
print(diff_table.round(2).to_string(index=False))

# ------------------------------------------------------------------ plot
fig, ax = plt.subplots(figsize=(6, 4))
for label, (t, r) in series.items():
    if avg_minutes > 0:
        window = avg_minutes * 60
        block = (t // window).astype(int)
        s = pd.Series(r, index=block).groupby(level=0).mean()
        t_plot, y_plot = (s.index.values + 0.5) * window, s.values
    else:
        t_plot, y_plot = t, r
    ax.plot(t_plot, y_plot, color=colors[label], linestyle=linestyles[label], label=label)

ax.set_title(f"Domain-Total PM10 Emission ({avg_minutes}-min mean) for 2020-09-12" if avg_minutes > 0
             else "Domain-Total PM10 Emission")


# extra x tick for the spinup time, in the line's colour
ax.set_xlabel("Time (UTC)")
xlo, xhi = ax.get_xlim()

def utc_ticks(start, xlo, xhi, step_h=3):
    """Offsets in seconds of every step_h-hourly clock time inside [xlo, xhi]."""
    t = (start + timedelta(seconds=xlo)).replace(minute=0, second=0, microsecond=0)
    t -= timedelta(hours=t.hour % step_h)
    ticks = []
    while (t - start).total_seconds() <= xhi:
        s = (t - start).total_seconds()
        if s >= xlo:
            ticks.append(s)
        t += timedelta(hours=step_h)
    return np.array(ticks)

def utc_label(start, s):
    t = start + timedelta(seconds=float(s))
    lab = t.strftime("%H:%M")
    return lab

spin_t = 1800
# x ticks as UTC clock times, plus the spin-up time in the line's colour
xt = with_tick(utc_ticks(start_utc, xlo, xhi), spin_t, xlo, xhi, min_gap=2000)
ax.set_xticks(xt)
ax.set_xticklabels([utc_label(start_utc, v) for v in xt])

ax.set_ylabel("PM10 emission (kg/s)")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("emis_domain_total.png", dpi=150)
plt.show()

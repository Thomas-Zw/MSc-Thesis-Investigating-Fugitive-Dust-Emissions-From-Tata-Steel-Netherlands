import glob
import numpy as np 
import matplotlib.pyplot as plt
import xarray as xr


def block_mean(t, y, width=3*60*60):
    """Average y over consecutive windows of `width` seconds.
    Returns the window centres and the mean in each window.
    Windows with fewer than half the expected samples (e.g. the single
    last point at t = end) are dropped."""
    t = np.asarray(t)
    dt = np.median(np.diff(t))
    min_n = 0.5 * width / dt
    bins = (t // width).astype(int)

    t_out, y_out = [], []
    for b in np.unique(bins):
        sel = bins == b
        if sel.sum() >= min_n:
            t_out.append((b + 1) * width)
            y_out.append(y[sel].mean())
    return np.array(t_out), np.array(y_out)

# load pm10 emis files
kmax_emis = 1 
jtot_arr = [
    #1250,
    624,312,156,78]
itot_arr = [
    #1250,
    624,312,156,78]

# pm10_files_8 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res8/pm10_emission.*"))
pm10_files_16 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res16/pm10_emission.*"))
pm10_files_32 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res32/pm10_emission.*"))
pm10_files_64 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res64/pm10_emission.*"))
pm10_files_128 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res128/pm10_emission.*"))

pm10_files_all = [pm10_files_16, pm10_files_32, pm10_files_64, pm10_files_128]


#ustar files
#ustar_files_8 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res8/ustar_data/ustar.xy.000.*"))
ustar_files_16 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res16/ustar_data/ustar.xy.000.*"))
ustar_files_32 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res32/ustar_data/ustar.xy.000.*"))
ustar_files_64 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res64/ustar_data/ustar.xy.000.*"))
ustar_files_128 = sorted(glob.glob("tata_steel_per_wind_dep_2020_1_2_res128/ustar_data/ustar.xy.000.*"))

ustar_files_all = [ustar_files_16, ustar_files_32, ustar_files_64, ustar_files_128]

# some basics for the plot
u_star_t = 0.55
spin_t = 1800
spin_col = 'xkcd:black'
thr_col = 'xkcd:green'



# some more basics
default_file = r"tata_steel_per_wind_dep_2020_1_2_res32/tata_steel_nl.default.0000000.nc"

# rhoref lives in the "default" group, zh in the root group
with xr.open_dataset(default_file, group="default") as ds_def:
    rhoref0 = ds_def["rhoref"].values[0]

with xr.open_dataset(default_file) as ds_root:
    zh = ds_root["zh"].values
dz0 = np.diff(zh)[0]


# plot both the ustar and total emissions in the same plot. init plot
fig = plt.figure(figsize=(12,3))
gs = fig.add_gridspec(1, 2, width_ratios=[1,1],
                            hspace=0.12, wspace=0.25)
ax_us = fig.add_subplot(gs[0, 0])               # ustar left
ax_pm  = fig.add_subplot(gs[0, 1])               # PM10 right

colors = ['#377eb8', '#ff7f00',
                  '#f781bf', '#984ea3',
                  '#999999', '#e41a1c', '#dede00']
linestyles = ["--", "-", "-.", (5,(10,3)), "."]

plt_idx = 0



for jtot, itot, pm10_files, ustar_files in zip(jtot_arr, itot_arr, pm10_files_all, ustar_files_all):

    dx = 10000/itot
    dy = 10000/jtot

    # get the times
    emis_times = np.array([int(f.split(".")[-1]) for f in pm10_files])

    # reshape to our stack
    pm10_emis_stack = np.stack([
        np.fromfile(f, dtype = np.float32).reshape(kmax_emis, jtot, itot) for f in pm10_files
    ])   #t, z, j, i

    # Each cell: kg/kg/s -> kg/s. So, for all times, at the surface (k=0, where emissions are), multiply all cells by their density and height and area
    mass_rate_per_cell = pm10_emis_stack[:, 0, :, :] * rhoref0 * dz0 * dx*dy # t,j,i
    # equivalently: multiply by rhoref to get kg/kg/s * kg/m^3 -> kg/m^3/s
    # multiply by dz0 to get kg/m^3/s * m = kg/m^2/s
    # then add dx and dy to get kg/m^2/s * m^2 = kg/s

    # get the domain total over time and footprint
    pm10_domain_total = mass_rate_per_cell.sum(axis=(1, 2))   # sum over j,i so left w t

    # get time for ustar
    ustar_times = np.array([int(f.split('.')[-1]) for f in ustar_files])
    # again the stack, no z as this is just an xy at the surface
    ustar_stack = np.stack([
    np.fromfile(f, dtype=np.float32).reshape(jtot, itot) for f in ustar_files 
    ]) # t,j, i 
        
    ustar_footprint_mean = ustar_stack.mean(axis=(1,2))       # from t,j,i -> axis 1,2 means t left


    t_us, us_avg = block_mean(ustar_times, ustar_footprint_mean)
    t_pm, pm_avg = block_mean(emis_times, pm10_domain_total)

    ax_us.plot(t_us, us_avg, color=colors[plt_idx], linestyle=linestyles[plt_idx], label=f"{np.floor(dx)} m")
    ax_pm.plot(t_pm, pm_avg, color=colors[plt_idx], linestyle=linestyles[plt_idx], label=f"{np.floor(dx)} m")

    plt_idx += 1


def with_tick(ticks, value, lo, hi, min_gap):
    """Keep ticks inside [lo, hi], drop ones too close to `value`, add `value`."""
    keep = [t for t in ticks if lo <= t <= hi and abs(t - value) > min_gap]
    return np.sort(np.append(keep, value))


ax_us.vlines(1800, -1,2, label = "Spinup", color = "xkcd:black", linestyle = '--')
ax_us.set_ylabel('u* (m/s)')
ax_us.set_xlim(min(emis_times)-2000,max(emis_times)+2000)
ax_us.set_xlabel("Time since start (s)")
ax_us.hlines(0.55, -100000,100000, label = r"$u*_t$", color = "xkcd:green", linestyle="--")
ax_us.set_ylim(0,1.2)
ax_us.set_title("Averaged Friction Velocity")

ax_pm.vlines(1800, -100,100, label = "Spinup", color = "xkcd:black", linestyle = '--')
ax_pm.set_ylabel('PM10 emission rate (kg/s)')
ax_pm.set_xlim(min(emis_times)-2000,max(emis_times)+2000)
ax_pm.set_xlabel("Time since start (s)")
ax_pm.set_ylim(-2,max(pm_avg)+2)
ax_pm.set_title("Averaged PM10 Emissions")


fig.suptitle("3 Hour Averaged Friction Velocity and PM10 Emissions Over The Domain for Different Resolutions for 2020-01-02",
             y= 1.05)


# extra y tick (left axis) for the threshold, in the line's colour
yt = with_tick(ax_us.get_yticks(), u_star_t, 0, 1.2, min_gap=0.06)
ax_us.set_yticks(yt)
ax_us.set_yticklabels([f'{v:g}' for v in yt])
for lab, v in zip(ax_us.get_yticklabels(), yt):
    if np.isclose(v, u_star_t):
        lab.set_color(thr_col)
        lab.set_fontweight('bold')

start_s = 6 * 3600   # sim start in seconds after 00:00 UTC, set from datetime_utc in your .ini


def hhmm(s):
    h, m = divmod(int(round(s)) // 60, 60)
    return f"{h % 24:02d}:{m:02d}"

ax_pm.set_xlabel("Time on 2021-02-24 (UTC)")
ax_us.set_xlabel("Time on 2021-02-24 (UTC)")

def clock_ticks(ax, start_s, step=3 * 3600):
    xlo, xhi = ax.get_xlim()
    # ticks at clock multiples of `step`, converted back to sim seconds
    first = np.ceil((xlo + start_s) / step) * step - start_s
    xt = with_tick(np.arange(first, xhi, step), spin_t, xlo, xhi, min_gap=2000)
    ax.set_xticks(xt)
    ax.set_xticklabels([hhmm(v + start_s) for v in xt])
    for lab, v in zip(ax.get_xticklabels(), xt):
        if np.isclose(v, spin_t):
            lab.set_color(spin_col)
            lab.set_fontweight('bold')

clock_ticks(ax_pm, start_s)
clock_ticks(ax_us, start_s)



# one combined legend
handles, labels = ax_us.get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.19),   # shift below figure; tweak as needed
    ncol=6,                         # spread across columns instead of stacking vertically
    fontsize=12,
    frameon=True,
    )

plt.savefig('resolutions_ustar_pm10.png',dpi=200, bbox_inches='tight')

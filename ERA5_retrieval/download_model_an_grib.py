import cdsapi
import subprocess
import os
from datetime import date, timedelta

# --- match your ls2d_settings ---
central_lat = 52.48
central_lon = 4.60
area_size = 3
era5_path = '/home/WUR/zwart093/microhh/cases/external_input/LS2D_ERA5/'
case_name = 'tata_steel_nl'

# --- days to download (inclusive) ---
start_day = date(2020, 1, 2)
end_day   = date(2020, 1, 3)
# or an explicit list instead:
days = [date(2020, 1, 2), date(2020, 1, 3)]
#days = [start_day + timedelta(n) for n in range((end_day - start_day).days + 1)]

lat_n = central_lat + area_size
lat_s = central_lat - area_size
lon_w = central_lon - area_size
lon_e = central_lon + area_size

model_levels = '/'.join(str(i) for i in range(1, 138))
times = '/'.join(f'{i:02d}:00:00' for i in range(24))

client = cdsapi.Client()
failed = []

for d in days:
    out_dir = f'{era5_path}/{case_name}/{d.year:04d}/{d.month:02d}/{d.day:02d}'
    os.makedirs(out_dir, exist_ok=True)
    grib_file = f'{out_dir}/model_an.grib'
    nc_file   = f'{out_dir}/model_an.nc'

    if os.path.isfile(nc_file):
        print(f'{d}: {nc_file} already exists, skipping.')
        continue

    request = {
        'class': 'ea',
        'date': d.strftime('%Y-%m-%d'),
        'expver': '1',
        'levelist': model_levels,
        'levtype': 'ml',
        'param': '75/76/130/131/132/133/135/203/246/247',
        'stream': 'oper',
        'time': times,
        'type': 'an',
        'area': f'{lat_n}/{lon_w}/{lat_s}/{lon_e}',
        'grid': '0.25/0.25',
        'format': 'grib',
    }

    try:
        print(f'{d}: submitting GRIB request for model_an...')
        client.retrieve('reanalysis-era5-complete', request, grib_file)
        print(f'{d}: converting GRIB to NetCDF...')
        subprocess.run(['grib_to_netcdf', '-o', nc_file, grib_file], check=True)
        os.remove(grib_file)   # not needed once the .nc exists
        print(f'{d}: done -> {nc_file}')
    except Exception as e:
        print(f'{d}: FAILED ({e})')
        failed.append(d)

print()
print('Failed days:', [str(d) for d in failed] if failed else 'none')

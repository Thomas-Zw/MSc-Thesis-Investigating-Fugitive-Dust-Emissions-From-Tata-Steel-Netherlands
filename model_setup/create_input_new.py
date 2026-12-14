#
# This file is part of LS2D.
#
# Copyright (c) 2017-2025 Wageningen University & Research
# Author: Bart van Stratum (WUR)
#
# LS2D is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# LS2D is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with LS2D.  If not, see <http://www.gnu.org/licenses/>.
#

from datetime import timedelta
import argparse
import shutil
import sys
import os

import pandas as pd
import numpy as np
import xarray as xr

# pip install ls2d
import ls2d

# pip install microhhpy
from microhhpy.real import create_input_from_regular_latlon
from microhhpy.real import create_sst_from_regular_latlon
from microhhpy.real import regrid_les, link_bcs_from_parent, link_buffer_from_parent
from microhhpy.land import create_land_surface_input, Land_surface_input
from microhhpy.thermo import calc_moist_basestate, save_basestate_density, read_basestate_density
from microhhpy.io import read_ini, check_ini, save_ini, save_case_input
from microhhpy.chem import get_rfmip_species, fit_gaussian_curve
from microhhpy.spatial import calc_vertical_grid_2nd
from microhhpy.chem import calc_tuv_photolysis
from microhhpy.utils import get_data_file
from microhhpy.logger import logger
from microhhpy.constants import xm_cams
from microhhpy.chem.emission_input import Emission_input

# Local settings and scripts.
from global_settings import sw_chemistry
from global_settings import float_type, ls2d_settings, env, outer_dom, vgrid
from global_settings import cams_eac4_variables, chemical_species, lumping_species
from global_settings import sw_dynamics_only
from corso_emissions import Corso_emissions
from matplotlib.path import Path
import matplotlib.pyplot as plt

import glob
from scipy import ndimage
from scipy.interpolate import interp1d


sw_windbreak = True # False = reference run without windbreak
windbreaks = {
    'wb_pile2': dict(
        lonlat=[(4.578125, 52.476768),
                (4.575723, 52.473290),
                (4.582872, 52.472787)],
        height=18.0,    # 
        k_loss=4.33,    # porosity term
    ),
}

# k_loss says how much pressure the air loses passing through wb, 
# relative to the wind's dynamic pressure: delta p = k_loss  1/2 rho U squared. See equation (3.8) in thesis


def ensure_binary_precision(path, shape, dtype):
    """
    Cast a raw MicroHH binary file to the requested dtype.
    """
    dtype = np.dtype(dtype)
    path = str(path)
    count = int(np.prod(shape))
    size = os.path.getsize(path)

    if size == count * dtype.itemsize:
        return

    if size == count * np.dtype(np.float32).itemsize:
        source_dtype = np.float32
    elif size == count * np.dtype(np.float64).itemsize:
        source_dtype = np.float64
    else:
        raise ValueError(
            f'Unexpected size for {path}: {size} bytes for shape {shape}')

    data = np.fromfile(path, dtype=source_dtype)
    data.astype(dtype).tofile(path)
    logger.info(f'Converted {path} from {np.dtype(source_dtype)} to {dtype}')


def read_era5_cams(ls2d_settings, start_date, end_date, cams_variables, vgrid):
    """
    Read / process ERA5 and CAMS data using (LS)2D.
    Returns the 3D fields (needed for open boundaries),
    and vertical profiles (needed for e.g. basestate).
    """
    logger.info('Reading ERA5 and CAMS using (LS)2D')

    ls2d_settings['start_date'] = start_date
    ls2d_settings['end_date'] = end_date

    era5 = ls2d.Read_era5(ls2d_settings)
    era5.calculate_forcings(n_av=0, method='2nd')
    era5_les = era5.get_les_input(vgrid.z)

    # Remove top ERA5 level, to stay within minium reference pressure RRTMGP.
    era5_les = era5_les.sel(lay=slice(0,135), lev=slice(0,136))

    # Mean profiles, only used for base-state density and dummy input model.
    era5_mean = era5_les.mean(dim='time')

    # Read CAMS data.
    #cams = ls2d.Read_cams(ls2d_settings, cams_variables)
    #cams.ds_ml = cams.ds_ml.rename({'go3': 'o3'})

    #cams_les = cams.get_les_input(vgrid.z)
    cams, cams_les = None, None

    return era5, era5_les, era5_mean, cams, cams_les


def create_nc_input(era5_1d, era5_1d_mean, cams_1d, df_tuv, domain, case_name):
    """
    Create `case_input.nc` file.
    """
    logger.info(f'Creating {case_name}_input.nc')

    # RFMIP concentrations as background species for RTE+RRTMGP.
    lon = domain.proj.central_lon
    lat = domain.proj.central_lat
    rfmip = get_rfmip_species(lat, lon, exp=0)

    # Scalar fields from CAMS. Input CAMS = mass mixing ratio (kg/kg), convert to volume mixing ratio.
    species_cams = {}
    for specie in chemical_species:
        if specie in ('co2', 'pm10'):
            species_cams[specie] = np.zeros((len(era5_1d.time_sec),vgrid.kmax))
        elif specie not in lumping_species:
            species_cams[specie] = cams_1d[specie].values * xm_cams['air'] / xm_cams[specie]

    # Sum lumped species as sum of converted volume mixing ratios.
    for output_specie, sub_species in lumping_species.items():
        species_cams[output_specie] = np.zeros_like(cams_1d['no2'])
        for sub_specie in sub_species:
            species_cams[output_specie] += cams_1d[sub_specie].values * xm_cams['air'] / xm_cams[sub_specie]

    eps = xm_cams['h2o'] / xm_cams['air']
    h2o = era5_1d['qt'][0,:] / (eps - eps * era5_1d['qt'][0,:])
    nudgefac = np.ones(vgrid.kmax) / 10800      # s-1

    init_profiles = {
            'z': vgrid.z,
            'thl': era5_1d['thl'][0,:],
            'qt': era5_1d['qt'][0,:],
            'u': era5_1d['u'][0,:],
            'v': era5_1d['v'][0,:],
            'o3': era5_1d['o3'][0,:]*1e-6,
            'h2o': h2o,
            'nudgefac': nudgefac}

    for name, conc in species_cams.items():
        init_profiles[name] = conc[0,:]

    radiation  = {
        'z_lay': era5_1d_mean['z_lay'  ],
        'z_lev': era5_1d_mean['z_lev'  ],
        'p_lay': era5_1d_mean['p_lay'  ],
        'p_lev': era5_1d_mean['p_lev'  ],
        't_lay': era5_1d_mean['t_lay'  ],
        't_lev': era5_1d_mean['t_lev'  ],
        'o3':    era5_1d_mean['o3_lay' ]*1e-6,
        'h2o':   era5_1d_mean['h2o_lay']}

    # NOTE: not used with heterogeneous surface, but still required by MicroHH.
    soil_index = int(era5_1d.type_soil-1)  # -1 = Fortran -> C indexing
    soil = {
            'z': era5_1d.zs[::-1],
            'theta_soil': era5_1d.theta_soil[0,::-1],
            't_soil': era5_1d.t_soil[0,::-1],
            'index_soil': np.ones(4) * soil_index,
            'root_frac': era5_1d.root_frac_low_veg[::-1]}

    for name, conc in rfmip.items():
        if name not in species_cams:
            init_profiles[name] = conc
        radiation[name] = conc

    # Photolysis rates.
    if sw_chemistry:
        time_chem = np.array(
            (df_tuv.index - df_tuv.index[0]).total_seconds(),
            dtype=float_type
        )
        emi_isop = np.zeros_like(time_chem)
        emi_no = np.zeros_like(time_chem)

        tdep_chem = {
            'time_chem': time_chem,
            'jo31d': df_tuv.jo31d,
            'jh2o2': df_tuv.jh2o2,
            'jno2': df_tuv.jno2,
            'jno3': df_tuv.jno3,
            'jn2o5': df_tuv.jn2o5,
            'jch2or': df_tuv.jch2or,
            'jch2om': df_tuv.jch2om,
            'jch3o2h': df_tuv.jch3o2h,
            'emi_isop': emi_isop,
            'emi_no': emi_no,
        }

        for name, value in tdep_chem.items():
            value = np.asarray(value, dtype=float_type)
            if np.any(~np.isfinite(value)):
                logger.warning(f'Chemistry timedep {name} contains NaNs/Infs; replacing with zero.')
            tdep_chem[name] = np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        tdep_chem = None

    # Time dependent emissions niet nu
    tdep_source = None

    # Large-scale forcings and inflow.
    tdep_ls = {
        'time_ls': era5_1d.time_sec,
        'u_geo' : era5_1d.ug,
        'v_geo' : era5_1d.vg,
        'thl_nudge' : era5_1d.thl,
        'qt_nudge' : era5_1d.qt,
        'u_nudge' : era5_1d.u,
        'v_nudge' : era5_1d.v,
        'thl_ls' : era5_1d.dtthl_advec,
        'qt_ls' : era5_1d.dtqt_advec,
        'u_ls' : era5_1d.dtu_advec,
        'v_ls' : era5_1d.dtv_advec,
        'w_ls' : era5_1d.wls}

    for name, conc in species_cams.items():
        tdep_ls[f'{name}_nudge'] = conc
        tdep_ls[f'{name}_inflow'] = conc

    # Save in NetCDF format.
    save_case_input(
        case_name = case_name,
        init_profiles = init_profiles,
        radiation = radiation,
        soil = soil,
        tdep_ls = tdep_ls,
        tdep_chem = tdep_chem,
        tdep_source = tdep_source,
        output_dir = domain.work_dir)


def create_ini(domain, era5_1d, species, fields_emis, source_ktot, times, case_name, sw_windbreak=False, ktot_canopy=None):
    """
    Read base .ini file and fill in details.
    """
    logger.info(f'Creating {case_name}.ini')

    child = domain.child
    parent = domain.parent

    ini = read_ini(f'{case_name}.ini.base')

    ini['master']['npx'] = domain.npx
    ini['master']['npy'] = domain.npy

    ini['grid']['itot'] = domain.itot
    ini['grid']['jtot'] = domain.jtot
    ini['grid']['ktot'] = vgrid.kmax

    ini['grid']['xsize'] = domain.xsize
    ini['grid']['ysize'] = domain.ysize
    ini['grid']['zsize'] = vgrid.zsize

    ini['grid']['lat'] = domain.proj.central_lat
    ini['grid']['lon'] = domain.proj.central_lon

    ini['buffer']['zstart'] = 0.75 * vgrid.zsize
    
    if species:
        ini['boundary']['scalar_outflow']=species
        ini['fields']['slist']=species
    else:
        ini['boundary'].pop('scalar_outflow',None)
        ini['fields'].pop('slist',None)

    ini['chemistry']['swchemistry'] = sw_chemistry
    ini['deposition']['swdeposition'] = sw_chemistry

    ini['force']['fc'] = era5_1d.fc
    nudge_species = [s for s in species if s != 'pm10']
    ini['force']['nudgelist'] = ['thl', 'qt', 'u', 'v'] + nudge_species
    ini['force']['timedeplist_nudge'] = ['thl', 'qt', 'u', 'v'] + nudge_species


    
    ini['advec']['fluxlimit_list'] = ['qt'] + species
    ini['limiter']['limitlist'] = ['qt'] + species

    ini['time']['endtime'] = (domain.end_date - domain.start_date).total_seconds()
    ini['time']['datetime_utc'] = domain.start_date.strftime('%Y-%m-%d %H:%M:%S')


    if fields_emis:
        ini['source']['swsource'] = '3d'
        ini['source']['ktot'] = int(source_ktot)
        ini['source']['swtimedep'] = True
        loadtime_interval = int(times[1] - times[0])
        ini['source']['loadtime'] = loadtime_interval
        ini['source']['swheat'] = False
        ini['source']['sourcelist'] = fields_emis
    else:
        ini['source']['swsource'] = 0
        for k in ['ktot','swtimedep','loadtime','swheat','sourcelist']:
            ini['source'].pop(k,None)
	
    for k in [
        'source_x0', 'source_y0', 'source_z0',
        'sigma_x', 'sigma_y', 'sigma_z',
        'strength', 'swvmr',
        'line_x', 'line_y', 'line_z'
    ]:
        if k in ini['source']:
            del ini['source'][k]
    
    
    if 'pm10' in species:
        ini['cross']['crosslist'] += ['pm10', 'pm10_path']


    # set location fo which you want column output
    stations = {
    "reyndersweg": (52.477999, 4.578774),
    "kanaaldijk": (52.463040, 4.601776),
    "bosweg": (52.490055185858544, 4.599313097403035),
    "banjaert": (52.49400100204348, 4.602381978418795),
    "staalstraat": (52.474402527456874, 4.628524093223253),
    "beverwijk":  (52.48927073979118, 4.640535615814039),
    "ijmuiden": (52.462247, 4.554994),
    "KNMI wijk aan zee":(52.50533671714457, 4.60292405768537),
     }

    xs, ys = [], []
    for name, (lat, lon) in stations.items():
        x, y = domain.proj.to_xy(lon, lat)
        xs.append(x)
        ys.append(y)

    ini['column']['coordinates[x]'] = ','.join(str(x) for x in xs)
    ini['column']['coordinates[y]'] = ','.join(str(y) for y in ys)
    
    if sw_windbreak:
        ini['canopy']['sw_canopy'] = True
        ini['canopy']['cd'] = 0.675
        ini['canopy']['sw_3d_pad'] = True
        ini['canopy']['ktot_canopy'] = int(ktot_canopy)
    else:
        ini.pop('canopy', None)


    # Check if all None values are set.
    check_ini(ini)

    # Write to output .ini file.
    save_ini(ini, f'{domain.work_dir}/{case_name}.ini')


def create_surface_input(era5, era5_mean, domain, env):
    """
    Create land-surface (vegetation) and sea (SST) input.
    """
    logger.info(f'Creating spatial (land-) surface input')

    # Default soil depths IFS.
    z_soil = np.array([-0.035, -0.175, -0.64 , -1.945])[::-1]

    # Land-surface / vegetation properties from global LCC dataset (100 m resolution).
    lu_lcc = create_land_surface_input(
        domain.proj.lon,
        domain.proj.lat,
        z_soil,
        land_use_source='lcc_100m',
        land_use_tiff=env['lcc_path'],
        save_binaries=True,
        output_dir=domain.work_dir,
        save_netcdf=True,
        netcdf_file='lsm_input.nc')

    land_surface_2d_fields = [
        'alb_dif', 'alb_dir',
        'c_veg', 'cs_veg', 'gD',
        'index_veg', 'lai',
        'lambda_stable', 'lambda_unstable',
        'rs_soil_min', 'rs_veg_min',
        'water_mask', 'z0h', 'z0m',
    ]

    for field in land_surface_2d_fields:
        ensure_binary_precision(
            f'{domain.work_dir}/{field}.0000000',
            (domain.jtot, domain.itot),
            float_type)

    ensure_binary_precision(
        f'{domain.work_dir}/root_frac.0000000',
        (len(z_soil), domain.jtot, domain.itot),
        float_type)

    # TODO: Init soil from HiHydroSoil. For now spatially homogeneous.
    soil = Land_surface_input(
        domain.itot,
        domain.jtot,
        4,
        exclude_veg=True,
        debug=True,
        float_type=float_type
    )

    soil.theta_soil[:,:,:] = era5_mean.theta_soil.values[::-1, None, None]
    soil.t_soil[:,:,:] = era5_mean.t_soil.values[::-1, None, None]
    soil.index_soil[:,:,:] = int(era5_mean.type_soil) - 1  # FORTRAN -> C
    soil.to_binaries(path=domain.work_dir, allow_overwrite=True)

    # Create SSTs from ERA5.
    sst_les = create_sst_from_regular_latlon(
        era5.sst[0],
        era5.lons,
        era5.lats,
        domain.proj.lon,
        domain.proj.lat,
        float_type=float_type)

    if np.any(np.isnan(sst_les)):
        logger.warning('SSTs contain NaNs! Setting to 290K...')
        sst_les[:,:] = 290.

    # We don't know water temperatures over land, and the extrapolated SSTs are of course not a very accurate estimation...
    # TODO: get inland water mask from Corine/LCC and let user define water/lake temperatures?
    sst_les[sst_les < 280] = 280
    sst_les.tofile(f'{domain.work_dir}/t_bot_water.0000000')


def calc_photolysis_rates(env, domain):
    """
    Calculate photolysis rates using TUV wrapper.
    """
    name = 'microh'   # Must be exactly 6 characters!

    # Default input file. Only start/end date and lat/lon location are updated.
    input_file = get_data_file('microhh_tuv.base')

    tuv_df = calc_tuv_photolysis(
            input_file,
            env['tuv_path'],
            name,
            domain.start_date,
            domain.end_date,
            domain.proj.central_lon,
            domain.proj.central_lat,
            suppress_stdout=True)

    return tuv_df


### this function has been changed to implement fugitive dust.
def create_3d_emissions(chemical_species, domain, vgrid, era5_1d, no_no2_ratio=0.95,
                        n_layers_area=1, sigma_x_pt=100, sigma_y_pt=100, sigma_z_pt=100):
    
    np_float = float_type

    dx = domain.xsize / domain.itot
    dy = domain.ysize / domain.jtot
    
    x = (np.arange(domain.itot) + 0.5) * dx
    y = (np.arange(domain.jtot) + 0.5) * dy
    z = vgrid.z

    if hasattr(vgrid, "dz"):
        dz_arr = np.asarray(vgrid.dz, dtype=np_float)
    else:
        z_edges = np.zeros(vgrid.kmax + 1, dtype=np_float)
        z_edges[1:-1] = 0.5 * (z[:-1] + z[1:])
        z_edges[-1] = vgrid.zsize
        dz_arr = np.diff(z_edges)

    # calculate rho ref
    # we do this based on the initial state. Rho may drift slightly in 12 hours, but this should be limited
    thl0 = era5_1d['thl'][0, :].values      # same profiles as init_profiles
    qt0  = era5_1d['qt'][0, :].values
    ps   = float(read_ini(f"{ls2d_settings['case_name']}.ini.base")['thermo']['pbot'])

    bs = calc_moist_basestate(thl0, qt0, ps, vgrid.z, vgrid.zsize)
    rho_ref = bs['rho'].astype(np_float)

    fields_emis = [s for s in ["co2", "no", "no2", "pm10"] if s in chemical_species] # selects the chemical species to consider based on global_settings.py

    # for time dependent emissions
    emis_dt = 60   # s, same as the u* output. Emissions updated every minute
    total_s = int((domain.end_date - domain.start_date).total_seconds()) # total model time frame
    times = np.arange(0, total_s + 1, emis_dt, dtype=np.int32)   # 721 steps for 12 h. All model time steps that have emissions (all minutes)

    # the 3d emissions field, here restricted to just the surface as all fugitive emissions happen at the surface 
    E3 = Emission_input(
        fields=fields_emis,
        times=times,
        x=x, y=y, z=z[:1],
        dz=dz_arr[:1],
        rho_ref=rho_ref[:1],
        float_type=np_float,
    )
    k10 = np.argmin(np.abs(vgrid.z - 10.0))
    u10_series = np.sqrt(era5_1d['u'][:, k10]**2 + era5_1d['v'][:, k10]**2).values
    era5_time_s = era5_1d.time_sec.values   # confirm this is the right coordinate name in your era5_1d

    u10_at_times = np.interp(times, era5_time_s, u10_series)
    
    target_lon = xr.DataArray(domain.proj.lon, dims=("y", "x"))
    target_lat = xr.DataArray(domain.proj.lat, dims=("y", "x"))

    nl = int(max(1, min(n_layers_area, vgrid.kmax)))

    #### wind dependent fugitive dust
    if "pm10" in E3.data:
	# get grid cells
        itot, jtot = domain.itot, domain.jtot
	
	# extract ustar files, obtained by doing a run without pm10, stored in the ustar_data directory
        files = sorted(glob.glob('ustar_data/ustar.xy.000.*'))
	
	# the above is a big datframe, we split it so that every ustar time is its own entry
        ustar_times = np.array([int(f.split('.')[-1]) for f in files]) # extract the times for which we have ustar (every minute)
        ustar_stack = np.stack([
            np.fromfile(f, dtype=np.float32).reshape(jtot, itot) for f in files
        ]) # reeshape the files so that they match the domain

        xx, yy = np.meshgrid(x, y)
        points = np.column_stack([xx.ravel(), yy.ravel()])

        # Define each source polygon separately -- any number of vertices, any shape. 
        # should be anti- or clockwise. Here clockwise
        source_polygons = {
            'pile_1': [
                (4.598645, 52.475116),
		(4.612182, 52.473396),
                (4.612020, 52.472693),
		(4.598464, 52.474495),
            ],
            'pile_2': [
	        (4.578459, 52.476734),
		(4.593794, 52.474562),
                (4.593540, 52.473327), 
                (4.579452, 52.470179),
                (4.579499, 52.473175),
		(4.575695, 52.473449),      
            ],
	    'pile_3': [
	        (4.588556, 52.476139),
		(4.593856, 52.475301),
		(4.593546, 52.474923),
		(4.588226, 52.475529), 
            ],
	    'pile_4': [
	    (4.598780, 52.478687),
	    (4.601488, 52.478388),
            (4.602844, 52.477523),
	    (4.602497, 52.476636),
	    (4.598623, 52.477157),
	    (4.598071, 52.477838),
	    ],
        }

	# threshold u star
        u_star_t = 0.55
	# no emis during spinup if desired. Here neglected to ensure plume initialized
        spinup_s = 0
	
	# initialize the footprint
        combined_footprint = np.zeros((domain.jtot, domain.itot), dtype=bool)
	
	# u star per cell, interpolated to emis times. So a function that gives the ustar domain/field for a given time (t -> (x,y))
        u_star_all = interp1d(ustar_times, ustar_stack, axis=0)(times)


	# loop over the different piles and their vertices
        for name, lonlat_list in source_polygons.items():
	    # get the grid cells of the lon lat coordinates
            xy = [domain.proj.to_xy(lon, lat) for lon, lat in lonlat_list]
            # make it a polygon
            polygon_path = Path(xy)
	    # add it to the footprint 
            footprint = polygon_path.contains_points(points).reshape(domain.jtot, domain.itot)
	    
	    # raise an error if there is no footprint (e.g. piles too small so fall within a grid cell)
            if footprint.sum() == 0:
                raise ValueError(f"Polygon '{name}' matched zero grid cells - check coordinates/domain bounds.")

            combined_footprint |= footprint  # crate a union of all the individual pile footprints

        
	    # area correction: true pile size/area of cells in model
	    
	    # transpose the xy tuples to all x values (stored in xs) and all y values (stored in ys_)
            xs_, ys_ = zip(*xy)
	    # shoelace formula for the area of a polygon, to get the area of this pile. This is the REAL area
            poly_area = 0.5 * abs(np.dot(xs_, np.roll(ys_, -1)) - np.dot(ys_, np.roll(xs_, -1)))
	    # this is the area the model treats as a pile. I.e. all the grid cells labeled "pile" multiplied by the area of a grid cell. MODELLED area
            mask_area = footprint.sum() * dx * dy
	    # model emits flux * mask area. Multiplying by this gives the actual flux * real pile_area (=poly_area)
            area_scale = poly_area / mask_area
	    # this method conserves total mass, not the local flux. In the model the  flux may be spread out (since it uses whole grid cells) or more concentrated (if it misses cells that have a pile in reality)
	    
	    # this is the T_r in equation (3.4) in the Thesis
            duration_s = 24*60*60
	    
	    # erosion potential (g/m2) per cell and time
            du = np.maximum(u_star_all-u_star_t, 0.0) #0 below threshold
	    # calc erosion potential (eq (3.2))
            P0 = 58*du**2 + 25*du 
	    
	    # emissions in kg/m2/s, only on this pile, 0 during spinup
            flux = 0.5*P0*1e-3/duration_s*area_scale  # eq (3.3), has the 1e-3 from (3.5)
            flux = np.where(footprint[None, :, :], flux, 0.0) # only this pile
            flux[times<spinup_s] = 0.0 # no emis before the emis spinup
	    
	    # kg/m2/s -> kg/kg/s (divide by height and density), eq  (3.5)    
        # adds the flux to the 3d emissions field
            E3.data["pm10"][:, 0, :, :] += (flux / (dz_arr[0] * rho_ref[0])).astype(np_float)
	    
        # Sanity-check plot with all polygons overlaid
        plt.pcolormesh(x, y, combined_footprint)
        for name, lonlat_list in source_polygons.items():
            xy = [domain.proj.to_xy(lon, lat) for lon, lat in lonlat_list]
            plt.scatter(*zip(*xy), label=name)
        plt.legend()
        plt.gca().set_aspect('equal')
        plt.savefig('footprint_check.png')

    E3.clip()
    source_ktot = int(E3.kmax)
    E3.to_binary(path=domain.work_dir)

    logger.info(f"Wrote 3D emission files with sourcelist = {fields_emis} and ktot = {source_ktot}")
    return fields_emis, source_ktot, times


def copy_lookup_tables(env, domain):
    """
    Copy required land-surface and radiation lookup tables.
    """
    logger.info(f'Copying lookup tables')

    microhh_path = env['microhh_path']
    gpt_path = env['gpt_path']

    rrtmgp_path = f'{microhh_path}/rte-rrtmgp-cpp/'
    rrtmgp_data_path = f'{microhh_path}/rte-rrtmgp-cpp/rrtmgp-data'

    to_copy = [
            (f'{gpt_path}/rrtmgp-gas-lw-g056-cf2.nc', 'coefficients_lw.nc'),
            (f'{gpt_path}/rrtmgp-gas-sw-g049-cf2.nc', 'coefficients_sw.nc'),
            (f'{rrtmgp_data_path}/rrtmgp-clouds-lw.nc', 'cloud_coefficients_lw.nc'),
            (f'{rrtmgp_data_path}/rrtmgp-clouds-sw.nc', 'cloud_coefficients_sw.nc'),
            (f'{rrtmgp_path}/data/aerosol_optics.nc', 'aerosol_optics.nc'),
            (f'{microhh_path}/misc/van_genuchten_parameters.nc', 'van_genuchten_parameters.nc')]

    for f in to_copy:
        target = f'{domain.work_dir}/{f[1]}'
        if not os.path.exists(target):
            shutil.copy(f[0], target)



def dist_to_polyline(px, py, xy):
    d = np.full(px.shape, np.inf)
    for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
        vx, vy = x1 - x0, y1 - y0
        t = np.clip(((px - x0)*vx + (py - y0)*vy) / (vx*vx + vy*vy), 0, 1)
        d = np.minimum(d, np.hypot(px - (x0 + t*vx), py - (y0 + t*vy)))
    return d


# Builds a pad[k, j, i] = zero everywhere except along windbreak, 
# where it = drag strength per cell. 
# MicroHH applies du/dt = -cd * pad * |U| * u in those cells.
def create_windbreak_pad(domain, vgrid, windbreaks, cd=0.675):
    """
    windbreaks: {name: dict(lonlat=[(lon, lat), ...], height=H [m], k_loss=K [-])}
    Writes pad.0000000 (shape ktot_canopy, jtot, itot) and returns ktot_canopy.
    """
    # get info of cells and create a full grid of the cells
    dx = domain.xsize / domain.itot
    dy = domain.ysize / domain.jtot
    x = (np.arange(domain.itot) + 0.5) * dx
    y = (np.arange(domain.jtot) + 0.5) * dy
    xx, yy = np.meshgrid(x, y)
    
    # extract the vgrid to get their height. these are the centre of the cells
    z = np.asarray(vgrid.z)
    
    # if vgrid provides the heights use them
    if hasattr(vgrid, 'zh') and len(vgrid.zh) == len(z) + 1:
        zh = np.asarray(vgrid.zh)
    # otherwise approximate the grid heights, which is half the gridbox total heights
    # these are boundary of the cells
    # z, the centre of the cells, is used only if the height of the cells isnt provided to approx the height
    else:
        zh = np.zeros(len(z) + 1)
	# finds where boundaries are based on the centres
        zh[1:-1] = 0.5 * (z[:-1] + z[1:])
        zh[-1] = vgrid.zsize
    # get the height of the cell boundaries (diff of boundaries)
    dz = np.diff(zh)

    # Fraction of each level below the windbreak top (handles a partly filled top cell).
    # so a cell with windbreak =1, without =0, with the top = frac of cell that has windbreak
    frac = {n: np.clip((w['height'] - zh[:-1]) / dz, 0, 1) for n, w in windbreaks.items()}
    # index of heighest cell with windbreak. +1 gives total cells with windbreak in them
    ktot_canopy = max(int(np.nonzero(f)[0].max()) + 1 for f in frac.values())
    
    # initialize the grid that contains the drag
    pad_3d = np.zeros((ktot_canopy, domain.jtot, domain.itot), dtype=float_type)

    for name, w in windbreaks.items():
        # project the windbreak to the domain
        xy = [domain.proj.to_xy(lon, lat) for lon, lat in w['lonlat']]
	#gives, for every gridcell, the distance to windbreak. Cells closer than half a cell are included
	#mostly for diagonal parts this adds some cells to not create very weird dynamics
        mask = dist_to_polyline(xx, yy, xy) <= 0.5 * dx
        if mask.sum() == 0:
            raise ValueError(f"Windbreak '{name}' matched zero grid cells.")
        
	# go from k_loss to a drag density
	# the source code uses du/dt = -cd*pad*|U|*u  , 
	# so the 1/2 term is absorbed in the cd and re appears later
	# pad acts as the area
	
	# multiply this by density to get a force per unit volume of air
	# so du/dt *rho = rho * ....
	# we then integrate over the thickness of the windbreak to go from drag per volume to drag per area
        # (thickness is dx approx)
	
	# the drag force is F = rho * cd *a*U^2*dx (when integrated)
	# we then have that delta P = rho *cd *a * U^2*dx
	# but also delta P = k_loss * 1/2 * rho *U^2  (eq for pressure drop for barrier)
	
	# both delta Ps have to equal
	
	# so we get a = k_loss/(2*cd*dx)
	# refine the grid -> a goes up -> drag stays the same
	
        a = w['k_loss'] / (2*cd * dx)          # 1/m, so that cd * a * dx = k_loss/2
        # set the cells with windbreak equal to a * fraction of the cell that has windbreak
	# so for the cell with the top of the windbreak it is a * frac of windbreak
        for k in range(ktot_canopy):
            pad_3d[k, mask] = np.maximum(pad_3d[k, mask], a * frac[name][k])

    pad_3d.tofile(f'{domain.work_dir}/pad.0000000')
    plt.figure()
    plt.pcolormesh(x, y, pad_3d[0] > 0)
    plt.gca().set_aspect('equal')
    plt.savefig(f'{domain.work_dir}/windbreak_check.png')
    plt.close()
    
    m = pad_3d[0] > 0
    n8 = ndimage.label(m, structure=np.ones((3, 3)))[1]   # corner contacts count as connected
    n4 = ndimage.label(m)[1]                              # only edge contacts count
    print('components, 8-connected:', n8, ' 4-connected:', n4)

    jj, ii = np.nonzero(m)
    pad_cells = 5
    j0, j1 = jj.min() - pad_cells, jj.max() + pad_cells
    i0, i1 = ii.min() - pad_cells, ii.max() + pad_cells
    plt.figure(figsize=(8, 8))
    plt.imshow(m[j0:j1, i0:i1], origin='lower', interpolation='nearest',
           extent=[x[i0] - dx/2, x[i1-1] + dx/2, y[j0] - dy/2, y[j1-1] + dy/2])
    for name, w in windbreaks.items():
        xyw = [domain.proj.to_xy(lon, lat) for lon, lat in w['lonlat']]
        plt.plot(*zip(*xyw), 'r.-')
    plt.savefig(f'{domain.work_dir}/windbreak_zoom.png')
    plt.close()
    return ktot_canopy






#def main():
if True:

    # Create work directory.
    if not os.path.exists(outer_dom.work_dir):
        os.makedirs(outer_dom.work_dir)
    if sw_windbreak:
        ktot_canopy = create_windbreak_pad(outer_dom, vgrid, windbreaks, cd=0.675)
    else:
        ktot_canopy = None
        stale = f'{outer_dom.work_dir}/pad.0000000'
        if os.path.exists(stale):
            os.remove(stale)
	    
    # Initial / boundary conditions from ERA5 / CAMS using (LS)2D.
    era5_3d, era5_1d, era5_1d_mean, cams_3d, cams_1d = read_era5_cams(
        ls2d_settings, outer_dom.start_date, outer_dom.end_date, cams_eac4_variables, vgrid)

    # factor used to force the wind speed. 1.0 if no forcing is applied 
    factor = 1.0 # 1.25 # 1.5

    for var in ['u', 'v', 'ug', 'vg']:
        era5_1d[var] = era5_1d[var] * factor

	# the 3d file is only used for sst and grid


    
    # Setup emissions from corso_ps_catalogue_v2.0 and corso_ps_* time/vertical profiles.
    # emissions = create_emissions(chemical_species, outer_dom, env, sigma_x=100, sigma_y=100, no_no2_ratio=0.95)

    # ---- DEBUG geostrophic wind ----
    print("fc =", era5_3d.fc if hasattr(era5_3d, "fc") else "no fc attr")
    print("ug_mean first time:", era5_3d.ug_mean[0, :20] if hasattr(era5_3d, "ug_mean") else "no ug_mean")
    print("vg_mean first time:", era5_3d.vg_mean[0, :20] if hasattr(era5_3d, "vg_mean") else "no vg_mean")

    print("era5_1d ug first time:", era5_1d["ug"][0, :20].values if "ug" in era5_1d else "no ug in era5_1d")
    print("era5_1d vg first time:", era5_1d["vg"][0, :20].values if "vg" in era5_1d else "no vg in era5_1d")

    # 3d emissions
    fields_emis, source_ktot, times = create_3d_emissions(
        chemical_species, outer_dom, vgrid, era5_1d, no_no2_ratio=0.95, n_layers_area=1, sigma_x_pt=100, sigma_y_pt=100, sigma_z_pt=100
    )

    # Calculate photolysis rates for KPP
    if sw_chemistry:
        df_tuv = calc_photolysis_rates(env, outer_dom)
    else:
        df_tuv = None

    # Create `case_input.nc` NetCDF file.
    create_nc_input(era5_1d, era5_1d_mean, cams_1d, df_tuv, outer_dom, ls2d_settings['case_name'])

    # Create `case.ini` from `case.ini.base`, filling in details.
    create_ini(outer_dom, era5_1d, chemical_species, fields_emis, source_ktot,times, ls2d_settings['case_name'], sw_windbreak, ktot_canopy)

    # Create land-surface (vegetation) and sea (SST) input.
    create_surface_input(era5_3d, era5_1d_mean, outer_dom, env)

    # Copy surface and radiation lookup tables.
    copy_lookup_tables(env, outer_dom)

    # Convert `case_input.nc` to float32 
    # ds = xr.open_dataset("tata_steel_nl_input.nc")

    # ds = ds.astype(np.float32)

    # ds.to_netcdf("tata_steel_nl_input.nc")

    # print("Done: converted to float32")


#if __name__ == '__main__':
#    main()

# MSc-Thesis-Investigating-Fugitive-Dust-Emissions-From-Tata-Steel-Netherlands

This repository functions as a suplement to my MSc Thesis. 
It includes the code I changed/wrote to do the data analysis, to MicroHH, and to analyse the output (against observations). 

Below a description of the repository is given.
The description consists of 3 parts, first the structure, then the working flow, and finally a description of what the different scripts do.
Model output is not stored as it is large, but can be easily retrieved after simulations. 
The model output used is:
- tata_steel_nl.column.*
- tata_setel_nl.default.*
- u, v, ustar, and PM10 .xy, .xz, and .yz (retrieved with cross_to_nc.py)
- ustar.xy.* and PM10.emis (CHECK THIS NAME)

------ Structure ------
- /ERA5_reetrieval: contains the two scripts needed to download the required ERA5 data for model simulations.
    - download_era5_cams.py 
    - download_model_an_grib.py

- /model_setup: contains the scripts and other files needed to initialize and run the model.
    - create_input_new.py 
    - global_settings.py 
    - tata_steel_gpu.job
    - tata_setel_nl.ini
    - tata_setel_nl.ini.base

- /results: contains the scripts used to create the results (i.e. figures and numbers).
    - chapter_2_code.py (reduced version has the output cleared)
    - chapter_3_code.py (reduced version has the output cleared)
    - cross_to_nc.py
    - emis_diff_ws_over_time.py
    - res_us_pm10_plot.py
    - vgrid.py

------ Working flow ------
1. Running without emissions
- Setup case in global_settings.py. For a new case, first set sw_dynamics_only = True to get the ustar files needed for the emissions.
- Download the ERA5 data needed (and ensure global_settings.py has the right directory linked to it) using download_era5_cams.py and thereafter download_model_an_grib.py (faster ways to download ERA5 exist an we encourage you to try them)
- Check the ini and ini.base files. Output can be limited to just ustar for this first run
- Run create_input_new.py
- Submit the run using tata_steel_gpu.job

2. Running with emissions
- Ensure ustar.xy files are stored (for example in a ustar_data directory)
- Change sw_dynamics_only to False in global_settings.py
- Allow for more output in ini and ini.base if desired
- Run create_input_new.py
- Submit run using tata_steel_gpu.job


------ Scripts ------
- avg_ustar.py used to determine the average ustar over the piles and how many cells (on average) exceed the threshold.
- chapter_2_code.py used to create the figures of chapter 2. Also used for the case selection.
- chapter_3_code.py used for figures and numbers in chapter 3 unless the figure/number is indicated at one of the scripts below.
- create_input_new.py used to initialize a run, changes the ini file and created the files needed for MicroHH to run.
- cross_to_nc.py used to make the cross sections (see https://microhh.readthedocs.io/en/latest/getting_started/converting_binaries.html)
- emis_diff_ws_over_time.py used for the emissions (60 min averaged) over time for the different wind speeds (Fig 3.7).
- emis_reduc.py used to determine the reduction in emissions per pile between two runs.
- global_settings.py used to set the information for the run (geographic, vgrid, domain, etc.).
- pm10_vs_ustar.py used for the plots that  plot the ustar and pm10 emissions over time for a model run.
- res_us_pm10_plot.py is used for the plot in chapter 4 (ustar and emissions for different resolutions).
- vgrid.py used for the figure of the vertical grid.

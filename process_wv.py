
from goesdl.geodesy import RectangularRegion
from goesdl.datasource import DatasourceAWS
from goesdl.downloader import Downloader
import numpy as np
from netCDF4 import Dataset
from glob import glob
import xarray as xr
from goesdl.goesr import GOESLatLonGrid, GOESImage, GOESDatasetInfo, GOESProductLocatorABIPP
from pathlib import Path
from goesdl.plotting import GSPlot, GSPlotParameter
from goesdl.enhancement import EnhancementScale, show_colormap, cmap
from IPython.display import Image
from goesdl.experimental.animation import create_animation
from concurrent.futures import ThreadPoolExecutor
import os
from multiprocessing import get_context
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend for matplotlib
import matplotlib.pyplot as plt

ORIGINS = "G17"
SCENE = "F"

LON_CEN = -119.4 # for PY: -58.50
LAT_CEN = 36.77 # for PY: -23.50

# Set the extent of the ROI (longitude and latitude field of view in degrees)
ROI_EXTENT = (11, 11)
ROI_CENTRE = (LON_CEN, LAT_CEN)
# Calculate the data domain and the plot limits
region = RectangularRegion.from_central_point(ROI_EXTENT, ROI_CENTRE)


# Set the path of the media repository
MEDIA_ROOT = Path("./media")

MEDIA_SUFFIX = ".png"

# Miscellaneous constants
DATE_FORMAT_DT = "%Y/%m/%d %H:%M:%S%:z"
DATE_FORMAT_IN = "%Y-%m-%dT%H:%M%z"
DATE_FORMAT_FG = "%Y/%m/%d %H:%M %Z"

TIME_START = "2020-08-16T00:00Z"
TIME_END = "2020-08-19T00:00Z"

EVENT = 'ABI_WV'
MEDIA_PATH = MEDIA_ROOT / EVENT
MEDIA_PATH.mkdir(parents=True, exist_ok=True)

# Set the path of the datasets repository
REPOSITORY_ROOT = Path("./data")
REPOSITORY_PATH = REPOSITORY_ROOT / EVENT
REPOSITORY_PATH.mkdir(parents=True, exist_ok=True)
from cartopy import crs as ccrs

# Create the target (plotting) projection

target_globe = ccrs.Globe(ellipse="WGS84")

target_crs = ccrs.PlateCarree(
    central_longitude=0.0,
    globe=target_globe,
)
def download(locator, repository_path):
  # GOES-R database is available from NOAA's AWS archive
  datasource = DatasourceAWS(locator)

  # Initialize the downloader with the locator and datasource
  downloader = Downloader(
      datasource=datasource,
      locator=locator,
      repository=repository_path,
      date_format=DATE_FORMAT_IN,
  )

  print(f"Coverage UTC start time : {TIME_START}")
  print(f"Coverage UTC end time   : {TIME_END or TIME_START}\n")

  files = downloader.download_files(
      start=TIME_START,
      end=TIME_END,
  )

  if not files:
      print("Unable to acquire files: no file found in the specified range\n")
  else:
      print(f"Successfully acquired {len(files)} files")

  return [repository_path / file for file in files]

def extract_data(dataset_paths):
    data_seq = []
    metadata_seq = []
    das = []
    
    mini, maxi =100, 0
    # Set the path and file name of the dataset and extract required data
    for i, dataset_path in enumerate(dataset_paths):
        try:
            with Dataset(dataset_path, "r") as dataframe:
                # Get all required data by entity in separate calls: lat. and
                # lon. grids, image data, coverage time*, metadata*).
                # *) These data are not required to plot the image, they are
                #    jus used to extract information for labeling the image.
                grid = GOESLatLonGrid(dataframe, region)  #, corners=True
                data = GOESImage(dataframe, grid)

                data_seq.append(data)
                mini = np.minimum(mini, np.nanmin(data.image))
                maxi = np.maximum(maxi, np.nanmax(data.image))

                metadata = GOESDatasetInfo(dataframe)
                metadata_seq.append(metadata)
                time = pd.to_datetime(metadata.coverage_start)
                time =time.tz_localize(None)
                da = xr.DataArray(data.image[np.newaxis, :, :], dims=["time", "y", "x"], 
                coords={
                    "lat": (["y", "x"], grid.lat),
                    "lon": (["y", "x"], grid.lon),
                    "time": [time]})
                das.append(da)
        except Exception as e:
            print(f"Error processing dataset {dataset_path}: {e}")
            continue
    da = xr.concat(das, dim="time")
    return data_seq, metadata_seq, da

def _plot_worker(args):
    (
        i,
        dataset_path,
        data,
        metadata,
        enhancement,
    ) = args

    plotter = GSPlot()
    #plotter.enhancement = enhancement
    plotter.crs = target_crs

    title_left = (
        f"{metadata.plaform_name} — "
        f"Channel {metadata.band_id} "
        f"({metadata.band_wavelength:.1f} μm)"
    )

    title_right = f"{metadata.coverage_end:{DATE_FORMAT_FG}}"

    cb_label = (
        f"{metadata.database_name} "
        f"{metadata.measurement_name} "
        f"[{metadata.units}]"
    )

    param = GSPlotParameter(
        (title_left, title_right),
        ("Longitude", "Latitude"),
        cb_label,
    )

    file_path = MEDIA_PATH / dataset_path.with_suffix(MEDIA_SUFFIX).name

    print(
        f"Dataset {i + 1}: "
        f"{metadata.dataset_name}"
    )

    plotter.plot(data, param, file_path,False)
    plt.close('all')

    return file_path


def plot_data(data_seq, metadata_seq, dataset_paths):

    data_min = np.inf
    data_max = -np.inf

    for data in data_seq:
        data_min = min(data_min, np.nanmin(data.image))
        data_max = max(data_max, np.nanmax(data.image))

    key_points = (data_min, data_max)

    enhancement = EnhancementScale.from_colormap(
        f"IRCOLOR {int(data_min)}-{int(data_max)}K",
        "jet_r",
        key_points,
    )
    media_files = []

    tasks = [
        (
            i,
            dataset_path,
            data_seq[i],
            metadata_seq[i],
            enhancement,
        )
        for i, dataset_path in enumerate(dataset_paths)
    ]


    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as executor:
        media_files = list(executor.map(_plot_worker, tasks))

    media_files = sorted(media_files, key=lambda x: x.name.split("_")[-1])
    return media_files
import pandas as pd

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download and plot GOES-R ABI Water Vapor data.")
    parser.add_argument("--layer", type=str, choices=["C08", "C09", "C10"], default="C10", help="Select the layer to plot (C08 or C10).")
    parser.add_argument("--step", type=str, required=True, choices=['download', 'extract', 'animate'], help="Select the step to perform: download, extract, or animate.")
    args = parser.parse_args()
    time_start = pd.to_datetime(TIME_START)
    time_end = pd.to_datetime(TIME_END)
    time_dir = f"{time_start.strftime('%Y%m%d')}-{time_end.strftime('%Y%m%d')}"
    locator = GOESProductLocatorABIPP("CMIP", "F", [args.layer], ORIGINS)
    if args.step == "download":
        dataset_paths = download(locator, REPOSITORY_PATH)
    elif args.step == "extract":
        print(f"Extracting data for layer {args.layer}...")
        dir = Path(f"data/{time_dir}")
        dir.mkdir(parents=True, exist_ok=True)
        dataset_paths = [Path(f) for f in glob(f"{REPOSITORY_PATH}/**/*{args.layer}*.nc", recursive=True)]
        data_seq, metadata_seq, da = extract_data(dataset_paths)
        da.to_netcdf(f'{dir}/ABI_WV_{args.layer}.nc', mode='w', format='NETCDF4', engine='netcdf4')
        media_files = plot_data(data_seq, metadata_seq, dataset_paths)
        media_dir = MEDIA_PATH / time_dir
        media_dir.mkdir(parents=True, exist_ok=True)
        create_animation(
            media_list=media_files,
            output_path=media_dir / f"{EVENT}_{args.layer}.gif",
            fps=5,
            loop=True,
        )
    elif args.step == 'animate':
        media_dir = MEDIA_PATH 
        media_files = sorted(media_dir.glob(f"*{args.layer}_*.png"), key=lambda x: x.name.split("_")[-1])
        create_animation(
            media_list=media_files,
            output_path=MEDIA_ROOT / "gif" / f"{EVENT}_{args.layer}.gif",
            fps=4,
            loop=True,
        )
    
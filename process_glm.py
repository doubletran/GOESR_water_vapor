
import pandas as pd
from process_wv import region
import xarray as xr
import glob
DATA_DIR = "data/GLM"
def process_thunder(ds):
    ds = ds.set_coords("lat")
    ds = ds.set_coords("lon")
    ds = ds.set_xindex("lon")
    ds = ds.set_xindex("lat")
    ds = ds.sel(lat=slice(region.yticks.max(), region.yticks.min()), lon=slice(region.xticks.min(), region.xticks.max()))
    return ds
def process_glm(file):
    ds = xr.open_dataset(file)
    ds = process_thunder(ds)
    from pathlib import Path
    file_name = Path(file).stem
    date_str = file_name.split("_")[2]
    date = pd.to_datetime(date_str, format="%Y%m%d")
    time = pd.date_range(start=date, periods=ds.sizes["TimeDim"], freq="h")
    time = pd.date_range(start=date, periods=ds.sizes["TimeDim"], freq="h")
    ds = ds.rename({"TimeDim": "time"})
    ds = ds.assign_coords(time=time)
    return ds
if __name__ == "__main__":
    glm_files = glob.glob(f"{DATA_DIR}/*.nc")
    ds_list = []
    for file in glm_files:
        print(f"Processing {file}...")
        ds = process_glm(file)
        ds_list.append(ds)
    ds_combined = xr.concat(ds_list, dim="time")
    ds_combined.to_netcdf(f"data/combined/glm.nc")

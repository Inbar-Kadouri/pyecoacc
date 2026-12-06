import os

import numpy as np
import pandas as pd

# Change this to the location the data will be downloaded to 
DATA_DIR = os.path.expanduser("~/Desktop/acc-data")
RAW_DIR = os.path.join(DATA_DIR, "raw")

SEGMENTS_DIR = os.path.join(DATA_DIR, "segments")


# Supported formats for segmented datasets
FORMAT_XYZXYZ = 1
FORMAT_LONG = 2
FORMAT_TENSOR = 3

# Column names in the segmented files written by make_benchmark.py
# (same values as ANIMAL_ID_COL_NAME / BEHAVIOR_COL_NAME in reader.py).
ID_COLUMN = "ID"
LABEL_COLUMN = "behavior"

# Columns that make_benchmark.py may keep next to the signal; never acceleration.
NON_SIGNAL_COLUMNS = (ID_COLUMN, LABEL_COLUMN, "start_time", "end_time")

# Group used for windows without an individual ID (e.g. Storks, Cranes).
UNKNOWN_ID = "unknown_ID"


def data_registry():
    """ Load the data registry
    """
    here = os.path.dirname(__file__)
    registry = pd.read_csv(os.path.join(here, "registry.csv"), index_col=0) 
    return registry

reg = data_registry()


def individuals_map():
    """ Load the corrections from dataset ID to individual animal (individuals.csv), if the file exists.
    Some datasets record several sessions of one animal under different IDs; mapping them to the
    animal keeps all of its windows in the same fold (animal-groups, LOIO validation).
    """
    path = os.path.join(os.path.dirname(__file__), "individuals.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["dataset", "ID", "individual"])
    return pd.read_csv(path, dtype=str)


# TODO: deal with this later 
# def load_raw_dataset(dataset_name):
#     load_func = eval(reg.loc[dataset_name, "loader"])
#     return load_func()


def load_segmented_dataset(dataset_name, format=FORMAT_XYZXYZ, data_dir=None):
    """Load one segmented dataset as a DataFrame (one row per window).

    Args:
        dataset_name (str): name of the dataset in the registry (e.g. "Harel-Baboons").
        format (int, optional): output format. Only FORMAT_XYZXYZ is supported for now.
        data_dir (str, optional): folder with the segmented files. Defaults to SEGMENTS_DIR.

    Returns:
        data (pd.DataFrame): the ID and behavior columns followed by the interleaved X, Y, Z samples.
    """
    segments_file = reg.loc[dataset_name, "segmented"] 
    data_dir = SEGMENTS_DIR if data_dir is None else data_dir
    # make_benchmark.py saves with index=False, so the first column is ID (not an index).
    data = pd.read_csv(os.path.join(data_dir, segments_file))
    # TODO: convert to the requested format
    return data


def load_all_segmented_datasets(format=FORMAT_XYZXYZ, data_dir=None):
    """
    Provides a convenient way to iterate over all segmented datasets in the data registry.
    
    Yields:
        tuple: A tuple containing the dataset name and the corresponding segmented dataset.
    """
    for dataset_name in reg.index:
        yield dataset_name, load_segmented_dataset(dataset_name, format=format, data_dir=data_dir)
    


def load_dataset(dataset_name, data_dir=None, merge_sessions=True):
    """Load one segmented dataset as arrays ready for model training and validation.

    Args:
        dataset_name (str): name of the dataset in the registry (e.g. "Harel-Baboons").
        data_dir (str, optional): folder with the segmented files. Defaults to SEGMENTS_DIR.
        merge_sessions (bool, optional): map IDs to individual animals using individuals.csv. Defaults to True.

    Returns:
        X (np.array): one row per window, interleaved samples x1, y1, z1, x2, y2, z2, ...
        y (np.array): behavior name of each window.
        individuals (np.array): individual ID of each window (used for animal-groups and LOIO validation).
            Windows without an ID get the group "unknown_ID".
    """
    data = load_segmented_dataset(dataset_name, data_dir=data_dir)

    missing = {ID_COLUMN, LABEL_COLUMN} - set(data.columns)
    if missing:
        raise ValueError(f"{dataset_name}: missing columns {sorted(missing)}")

    signal_columns = [c for c in data.columns if c not in NON_SIGNAL_COLUMNS]
    if len(signal_columns) == 0 or len(signal_columns) % 3 != 0:
        raise ValueError(f"{dataset_name}: expected a multiple of 3 acceleration columns, "
                         f"found {len(signal_columns)}")

    X = data[signal_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"{dataset_name}: the acceleration data contain NaN or infinite values")

    y = data[LABEL_COLUMN].astype(str).to_numpy()
    individuals = data[ID_COLUMN].fillna(UNKNOWN_ID).astype(str)
    if merge_sessions:
        corrections = individuals_map()
        corrections = corrections[corrections["dataset"] == dataset_name]
        individuals = individuals.replace(dict(zip(corrections["ID"], corrections["individual"])))
    individuals = individuals.to_numpy()
    return X, y, individuals

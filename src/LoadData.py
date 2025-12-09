from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import scipy.io as spio

def LoadDataSet(
    Name: str,
    DataDir:  str = "data"
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:

    # just to save time when typing in the file pathname
    DataPath = Path(DataDir) / f"{Name}.mat"
    if not DataPath.exists():
        raise FileNotFoundError(f"Dataset file not found: {DataPath}")

    # Loads .mat file and removes singleton dimensions
    Mat = spio.loadmat(DataPath, squeeze_me = True)

    D = Mat["d"]
    # .get prevents crashes if the dataset doesnt contain Index or Class
    Index = Mat.get("Index", None)
    Class = Mat.get("Class", None)

    # Convert .mat data into a 1D vector
    # Defining datatype prevents indexing errors
    if Index is not None:
        Index = np.asarray(Index).astype(int).ravel()
    if Class is not None:
        Class = np.asarray(Class).astype(int).ravel()

    D = np.asarray(D, dtype = float).ravel()

    return D, Index, Class
import numpy as np
import scipy.io as spio

from src.LoadData import LoadDataSet
from src.Detection import BandpassFilter, Envelope, ThresholdEstimateMAD, SpikeDetection
from src.Features import ExtractSpikeWaveforms, NormaliseWaveforms
from src.Classify import LoadClasifier

Frequency = 25000
PreSamples = 25
PostSamples = 50

SmoothWindow = 0.2
MADK = 7.0
RefractoryPeriod = 3.0
SearchRadius = 5

def RunIt(name: str):

    # Load data set

    D, _, _ = LoadDataSet(name, DataDir = "data")

    # Detect Spikes
    Filt = BandpassFilter(D, Frequency)
    Env = Envelope(Filt, Frequency, SmoothWindow)
    Thresh = ThresholdEstimateMAD(Env, MADK)

    DetectedIndex = SpikeDetection(
        Env,
        Frequency,
        Thresh,
        RefractoryPeriod,
        SearchRadius,
    )

    # Feature Extraction
    Waveforms, Kept = ExtractSpikeWaveforms(
        Filt,
        DetectedIndex,
        PreSamples,
        PostSamples,
    )

    DetectedIndex = DetectedIndex[Kept]

    Features = NormaliseWaveforms(Waveforms)
    
    # Classification
    Model = LoadClasifier("KNN_Model.joblib")
    PredictedClass = Model.predict(Features)

    # Save Output
    Output = {
        "Index": DetectedIndex.astype(int).reshape(1, -1),
        "Class": PredictedClass.astype(int).reshape(1, -1),
    }

    spio.savemat(f"{name}_output.mat", Output)
    print(f"{name}: saved {len(DetectedIndex)} spikes")

if __name__ == "__main__":
    for Dataset in ["D2", "D3", "D4", "D5", "D6"]:
        RunIt(Dataset)
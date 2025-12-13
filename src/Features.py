import numpy as np

def ExtractSpikeWaveforms(
    Signal: np.ndarray,
    SpikeIndex: np.ndarray,
    PreSamples: int,
    PostSamples: int,
):

    Waveforms = []
    # Kept stores indices of spikes where a full window could be extracted
    Kept = []

    for i, idx in enumerate(SpikeIndex):
        
        Start = idx - PreSamples
        End = idx + PostSamples

        if Start < 0 or End > len(Signal):
            continue

        Waveforms.append(Signal[Start : End])
        Kept.append(i)

    return np.asarray(Waveforms), np.asarray(Kept)

def NormaliseWaveforms(
    Waveforms: np.ndarray,
):

    Mean = Waveforms.mean(axis = 1, keepdims = True)
    Deviation = Waveforms.std(axis = 1, keepdims = True) + 1e-8

    return (Waveforms - Mean) / Deviation
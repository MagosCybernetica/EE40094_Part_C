import numpy as np

def ExtractSpikeWaveforms(
    Signal: np.ndarray,
    SpikeIndex: np.ndarray,
    PreSamples: int,
    PostSamples: int,
):

    WindowLength = PreSamples + PostSamples
    Waveforms = []

    for idx in SpikeIndex:
        
        Start = idx - PreSamples
        End = idx + PostSamples

        if Start < 0 or End > len(Signal):
            continue

        Waveforms.append(Signal[Start : End])

    return np.asarray(Waveforms)

def NormaliseWaveforms(
    Waveforms: np.ndarray,
):

    Mean = Waveforms.mean(axis = 1, keepdims = True)
    Deviation = Waveforms.std(axis = 1, keepdims = True) + 1e-8

    return (Waveforms - Mean) / Deviation
import numpy as np
from scipy.signal import butter, filtfilt

def BandpassFilter(
    Signal: np.ndarray,
    Frequency: float,
    CutoffLow: float = 300.0,
    CutoffHigh: float = 3000.0,
    Order: int = 3,
):

    NyquistRate = 0.5 * Frequency
    BandEdgeLow = CutoffLow / NyquistRate
    BandEdgeHigh = CutoffHigh / NyquistRate

    Numerator, Denominator = butter(Order, [BandEdgeLow, BandEdgeHigh], btype = 'bandpass')
    Filtered = filtfilt(Numerator, Denominator, Signal)
    
    return Filtered


def Envelope(
    Signal: np.ndarray,
    Frequency: float,
    WindowSmooth: float = 0.2, #in ms # not the same as the onme in notebook but i guess the dat we wre giving is just relaly clean, 0.0 might make it lose its  mind
):

    Rectified = np.abs(Signal)

    if WindowSmooth <= 0:
        return Rectified

    WindowLength = int(WindowSmooth * Frequency /1000.0)

    if WindowLength < 1:
        return Rectified

    Kernel = np.ones(WindowLength, dtype = float) / WindowLength
    EnvelopeArray = np.convolve(Rectified, Kernel, mode = "same")

    return EnvelopeArray

def ThresholdEstimate(
    Envelope: np.ndarray,
    k: float = 4.0,
):

    mu = np.mean(Envelope)
    sigma = np.std(Envelope)
    
    return mu + k * sigma

def SpikeDetection(
    Envelope: np.ndarray,
    Frequency: float,
    Threshold: float | None = None,
    RefractoryPeriod: float = 3.0,
    SearchRadius: int = 5,
):

    if Threshold is None:
        Threshold = ThresholdEstimate(Envelope)

    RefractorySamples = int(RefractoryPeriod * Frequency / 1000.0)
    n = len(Envelope)
    Indices: list[int] = []

    i = 0
    while i < n:
        if Envelope[i] > Threshold:
            #Look at only local maximum of this point
            Start = max(i - SearchRadius, 0)
            End = min(i + SearchRadius + 1, n)
            PeakRelative = np.argmax(Envelope[Start : End])
            PeakIndex = Start +PeakRelative

            Indices.append(PeakIndex)

            i = PeakIndex + RefractorySamples
        else:
            i += 1

    return np.asarray(Indices, dtype = int)

def ThresholdEstimateMAD(
    Envelope: np.ndarray,
    k: float = 7.0,
):

    Median = np.median(Envelope)
    MAD = np.median(np.abs(Envelope - Median))
    SigmaEstimate = MAD / 0.6745
    return Median + k * SigmaEstimate

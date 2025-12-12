import numpy as np

def EvaluateDetection(
    TrueIndex: np.ndarray,
    PredictedIndex: np.ndarray,
    Tolerance: int = 50,
):

    TrueIndex = np.asarray(TrueIndex, dtype = int)
    PredictedIndex = np.asarray(PredictedIndex, dtype = int)

    TrueIndex.sort()
    PredictedIndex.sort()

    #Pointers for indexing
    i = 0
    j = 0 
    TruePositive = 0

    NTrue = len(TrueIndex)
    NPredicted = len(PredictedIndex)

    while i< NTrue and j < NPredicted:

        Delta = PredictedIndex[j] - TrueIndex[i]

        if abs(Delta) <= Tolerance:

            # Actual spike
            TruePositive += 1
            i += 1
            j += 1

        # False positive  - Prediicted spike too early
        elif PredictedIndex[j] < TrueIndex[i] - Tolerance:
            j += 1

        # False negative - True spike too early
        else:
            i += 1

    FalsePositive = NPredicted - TruePositive
    FalseNegative = NTrue - TruePositive

    if (TruePositive + FalsePositive) > 0:
        Precision = TruePositive / ( TruePositive + FalsePositive)
    else: Precision = 0.0

    if (TruePositive + FalseNegative) > 0:
        Recall = TruePositive / ( TruePositive + FalseNegative)
    else: Precision = 0.0

    if  (Precision + Recall) > 0:
        F1 = 2 * Precision *Recall / (Precision + Recall)
    else: F1 = 0.0

    return Precision, Recall, F1

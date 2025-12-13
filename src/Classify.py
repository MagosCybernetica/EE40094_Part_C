import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier

def TrainKNNClassifier(
    Features: np.ndarray,
    Label: np.ndarray,
    k: int = 5,
    TestPercentage: float = 0.2,
    RandomState: int = 0, # For repeatability 
):
    XTrain, XTest, YTrain, YTest = train_test_split(
        Features,
        Label,
        test_size = TestPercentage,
        random_state = RandomState,
        stratify = Label
    )

    Model = KNeighborsClassifier(k)
    Model.fit(XTrain, YTrain)

    YPredicted = Model.predict(XTest)
    
    ## fro testing and debugging
    Report = classification_report(YTest, YPredicted, digits = 3)
    Confusion = confusion_matrix(YTest, YPredicted)

    Accuracy = (YPredicted == YTest).mean()

    return Model, Accuracy, Confusion, Report

def SaveClassifier(Model, Path: str):

    joblib.dump(Model, Path)

def LoadClasifier(Path: str):

    return joblib.load(Path)
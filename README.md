# EE40094_Part_C_jsz22

- Unzip files
- Place files in the following structure:

- EE40094_CW_C_jsz22/  
    - main.py
    - README.md
    - requirements.txt
    - KNN_Model.joblib
    - src/
        - Classify.py
        - Detection.py
        - Evaluate.py
        - Features.py
        - LoadData.py
    - data/
        - D1.mat
        - D2.mat
        - D3.mat
        - D4.mat
        - D5.mat
        - D6.mat

The dataset `.mat` files are **not included** in this submission and must be placed
in a folder named `data` located in the same directory as `main.py`.

- ## How to run the scripts  
1. Create and run a virtual envirnoment
2. Install dependencies from the `requirements.txt`
3. Place the dataset files into the `data/` folder
4. Run `main.py`

This will generate output files `D2_output.mat1 to `D6_output.mat`

## Example run code
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 main.py
```
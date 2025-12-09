import sys
from pathlib import Path

# Add src folder to import path
Root = Path(__file__).resolve().parent
sys.path.append(str(Root / "src"))

from LoadData import LoadDataSet

# Test the laoding function on D1
D, Index, Class = LoadDataSet("D1", DataDir = "data")

print("D length: ", len(D))
print("Index length: ", None if Index is None else len(Index))
print("Class length: ", None if Class is None else len(Class))

print("First 20 D: ", D[:20])
print("First 20 Index: ", Index[:20] if Index is not None else "None")
print("First 20 Class: ", Class[:20] if Class is not None else "None")

# Test the laoding function on D2
# D, Index, Class = LoadDataSet("D2", DataDir = "data")

# print("D length: ", len(D))
# print("Index length: ", None if Index is None else len(Index))
# print("Class length: ", None if Class is None else len(Class))

# print("First 20 D: ", D[:20])
# print("First 20 Index: ", Index[:20] if Index is not None else "None")
# print("First 20 Class: ", Class[:20] if Class is not None else "None")

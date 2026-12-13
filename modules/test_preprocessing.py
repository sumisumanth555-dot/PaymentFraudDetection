
from preprocessing import load_and_preprocess

X, y = load_and_preprocess()

print("\nFEATURE DATA:")
print(X.head())

print("\nTARGET DATA:")
print(y.head())

print("\nFINAL DATASET SHAPE:")
print("X:", X.shape)
print("y:", y.shape)

print("\nPREPROCESSING TEST SUCCESSFUL!")
import numpy as np, pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "00236/seeds_dataset.txt")
kolom = ["area", "perimeter", "compactness", "length",
         "width", "asymmetry", "groove", "class"]
df = pd.read_csv(url, sep=r"\s+", header=None, names=kolom)

label = "class"
df = df.sample(frac=1, random_state=42).groupby(label).head(33)
df.to_csv("seeds_99.csv", index=False)
print(df[label].value_counts())

X = df.iloc[:, :-1].values.astype(float)
y = df[label].values

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Normalisasi min-max (dari data latih saja)
mn, mx = X_tr.min(axis=0), X_tr.max(axis=0)
X_tr = (X_tr - mn) / (mx - mn)
X_te = (X_te - mn) / (mx - mn)

def knn_predict(x, X_train, y_train, k=3, metric="manhattan"):
    if metric == "manhattan":
        dist = np.abs(X_train - x).sum(axis=1)
    else:
        dist = np.sqrt(((X_train - x) ** 2).sum(axis=1))
    idx = np.argsort(dist)[:k]
    return Counter(y_train[idx]).most_common(1)[0][0]

for metric in ["manhattan", "euclidean"]:
    for k in [1, 3, 5, 7]:
        pred = np.array([knn_predict(x, X_tr, y_tr, k, metric)
                         for x in X_te])
        print(f"{metric:10s} K={k}: akurasi = "
              f"{(pred == y_te).mean()*100:.2f}%")

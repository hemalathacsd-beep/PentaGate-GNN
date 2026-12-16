"""Download the four benchmark datasets into data/ (public sources, unchanged files)."""
import os, urllib.request
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(D, exist_ok=True)
PLANETOID = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.{}.{}"
HETERO = "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data/{}.npz"
for name in ["cora", "citeseer"]:
    for part in ["x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"]:
        fn = f"ind.{name}.{part}"
        if not os.path.exists(f"{D}/{fn}"):
            urllib.request.urlretrieve(PLANETOID.format(name, part), f"{D}/{fn}")
for name in ["chameleon_filtered", "squirrel_filtered"]:
    if not os.path.exists(f"{D}/{name}.npz"):
        urllib.request.urlretrieve(HETERO.format(name), f"{D}/{name}.npz")
print("data ready in", D)

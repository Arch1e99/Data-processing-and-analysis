import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("ZAD 1")
def freq(x, prob=True):
    vals, counts = np.unique(x, return_counts=True)
    
    if prob:
        return vals, counts / len(x)
    return vals, counts

x_zad1 = [1, 1, 2, 3, 3, 3]
v1, p1 = freq(x_zad1, prob=True)
print("wartosci:")
print(v1)
print("prawdopodobienstwa:")
print(np.round(p1, 3))

v1_c, c1 = freq(x_zad1, prob=False)
print("licznosci:")
print(c1)

print("\nZAD 2")
def freq2(x, y, prob=True):
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) == 0:
        return [], np.array([])

    ux, ix = np.unique(x, return_inverse=True)
    uy, iy = np.unique(y, return_inverse=True)
    
    combined_idx = ix * len(uy) + iy
    u_comb, counts = np.unique(combined_idx, return_counts=True)
    
    vals_tuples = []
    for val in u_comb:
        idx_x = val // len(uy)
        idx_y = val % len(uy)
        
        val_x = ux[idx_x].item() if hasattr(ux[idx_x], 'item') else ux[idx_x]
        val_y = uy[idx_y].item() if hasattr(uy[idx_y], 'item') else uy[idx_y]
        
        vals_tuples.append((val_x, val_y))

    if prob:
        result = counts / len(x)
    else:
        result = counts

    return vals_tuples, result

x_zad2 = [0, 0, 1, 1]
y_zad2 = [1, 1, 0, 1]
v2, c2 = freq2(x_zad2, y_zad2, prob=False)
for pair, count in zip(v2, c2):
    print(f"{pair}: {count}")


print("\nZAD 3")
def entropy(x):
    v, p = freq(x, prob=True)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

print("entropy([1, 1, 1, 1]) =", entropy([1, 1, 1, 1]))
print("entropy([0, 1]) =", entropy([0, 1]))


print("\nZAD 4")
def infogain(x, y):
    hx = entropy(x)
    hy = entropy(y)
    
    v_xy, p_xy = freq2(x, y, prob=True)
    p_xy = p_xy[p_xy > 0]
    hxy = -np.sum(p_xy * np.log2(p_xy))
    
    return hx + hy - hxy

x_zad4 = [1, 1, 2, 2, 3, 3]
losowe_zad4 = np.random.randint(0, 2, len(x_zad4))

print("infogain(x, x) =", infogain(x_zad4, x_zad4))
print("infogain(x, losowe) =", round(infogain(x_zad4, losowe_zad4), 4))


print("\nZAD 5")
try:
    df = pd.read_csv('zoo.csv')
    print("pierwsze 5 wierszy:")
    print(df.head())
    print("\nnazwy kolumn:")
    print(df.columns)
except FileNotFoundError:
    print("plik zoo.csv nie zostal znaleziony w biezacym katalogu")
    df = None

print("\nZAD 6")
ig_zoo_results = []

if df is not None:
    y_zoo = df['type']

    features = [col for col in df.columns if col not in ['type', 'animal']]

    for f in features:
        ig = infogain(df[f], y_zoo)
        ig_zoo_results.append((f, ig))
        
    ig_zoo_results.sort(key=lambda item: item[1], reverse=True)

    for name, value in ig_zoo_results:
        print(f"{name}: {value:.2f}")
else:
    print("blad: brak ramki danych df")

print("\nZAD 7")
if df is not None and len(ig_zoo_results) > 0:
    top10 = ig_zoo_results[:10]
    names = [x[0] for x in top10]
    values = [x[1] for x in top10]
    
    plt.figure(figsize=(10, 6))
    plt.bar(names, values, color='skyblue')
    plt.xlabel('cecha')
    plt.ylabel('przyrost informacji')
    plt.title('top 10 cech wg przyrostu informacji (zoo.csv)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    print("\nZAD 8")
    print("67")

    print("\nZAD 9")
    print("0.67")
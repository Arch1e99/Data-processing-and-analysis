import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.decomposition import PCA

print("zad1")
def wiPCA(X, n_components):
    X_centered = X - np.mean(X, axis=0)
    cov_matrix = np.cov(X_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    eigenvectors_subset = eigenvectors[:, :n_components]
    X_reduced = np.dot(X_centered, eigenvectors_subset)
    
    return X_reduced, eigenvectors_subset, eigenvalues, np.mean(X, axis=0)

print("zad2")
np.random.seed(42)
A = np.random.randn(2, 2)
X2 = np.random.randn(200, 2) @ A

plt.figure()
plt.scatter(X2[:, 0], X2[:, 1], c='gray', edgecolors='blue')
plt.show()

print("zad3")
X2_reduced, evecs2, evals2, mean2 = wiPCA(X2, 1)
X2_proj = np.dot(X2_reduced, evecs2.T) + mean2

plt.figure()
plt.scatter(X2[:, 0], X2[:, 1], c='gray', edgecolors='blue', alpha=0.7)
plt.scatter(X2_proj[:, 0], X2_proj[:, 1], c='red', alpha=0.5)
plt.quiver(mean2[0], mean2[1], evecs2[0, 0], evecs2[1, 0], scale=5, color='black', zorder=5)
plt.show()

print("zad4")
iris = datasets.load_iris()
X_iris = iris.data
y_iris = iris.target
print(X_iris.shape, iris.feature_names, iris.target_names)

print("zad5")
X_iris_red, _, _, _ = wiPCA(X_iris, 2)

plt.figure()
colors = ['red', 'green', 'blue']
for i, target_name in enumerate(iris.target_names):
    plt.scatter(X_iris_red[y_iris == i, 0], X_iris_red[y_iris == i, 1], c=colors[i], label=target_name, edgecolors='gray')
plt.legend()
plt.show()

print("zad6")
digits = datasets.load_digits()
X_dig = digits.data
y_dig = digits.target
X_dig_red, _, _, _ = wiPCA(X_dig, 2)

plt.figure()
scatter = plt.scatter(X_dig_red[:, 0], X_dig_red[:, 1], c=y_dig, cmap='Spectral', alpha=0.6, edgecolors='none')
plt.colorbar(scatter)
plt.xlabel("skladowa 1")
plt.ylabel("skladowa 2")
plt.show()

print("zad7")
_, _, evals_dig, _ = wiPCA(X_dig, 64)
cum_var = np.cumsum(evals_dig) / np.sum(evals_dig)

plt.figure()
plt.plot(range(64), cum_var)
plt.xlabel("numer skladowej")
plt.ylabel("skumulowana wariancja")
plt.show()

k_90 = np.argmax(cum_var >= 0.9) + 1
print(k_90)

print("zad8")
pca_sk = PCA(n_components=2)
X_sk = pca_sk.fit_transform(X_iris)
X_wi, _, _, _ = wiPCA(X_iris, 2)

print(np.allclose(np.abs(X_wi), np.abs(X_sk), atol=1e-6))


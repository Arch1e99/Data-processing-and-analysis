import numpy as np
from numpy.lib.stride_tricks import as_strided

# ZADANIA PODSTAWOWE
a = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
b = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
transpose_b = np.transpose(b)
print(transpose_b)

x_arange = np.arange(100)
print(x_arange)

x_lins = np.linspace(0, 2, 10)
print(x_lins)

x_step5 = np.arange(0, 101, 5)
print(x_step5)

# LICZBY LOSOWE
x_random = np.round(np.random.normal(size=20), 2)
print(x_random)

x_genrandom = np.random.randint(1, 1001, 100)
print(x_genrandom)

x_matrix3x2_zeros = np.zeros((3, 2))
x_matrix3x2_ones = np.ones((3, 2))
print(x_matrix3x2_zeros)
print(x_matrix3x2_ones)

x_matrix = np.random.randint(1, 100, (5, 5), dtype=np.int32)
print(x_matrix)

a_tab = np.random.uniform(0, 10, 10)
print(a_tab)

b_tab = a_tab.astype(int)
print(b_tab)

a_tabint = np.round(a_tab).astype(int)
print(a_tabint)

print(np.array_equal(a_tab, b_tab))

# SELEKCJA DANYCH
b_sd = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.int32)
print(b_sd.ndim)
print(b_sd.size)
print(b_sd[0, 1])
print(b_sd[0, 3])
print(b_sd[0])
print(b_sd[:, 0])

c_sel = np.random.randint(0, 101, (20, 7))
print(c_sel[:, :4])

# DZIALANIA MAT i LOGIC
mat_a = np.random.randint(1, 11, (3, 3))
mat_b = np.random.randint(1, 11, (3, 3))

print(mat_a,mat_b)
print(mat_a + mat_b)
print(np.add(mat_a, mat_b))
print(mat_a - mat_b)
print(np.subtract(mat_a, mat_b))
print(mat_a * mat_b)
print(np.multiply(mat_a, mat_b))
print(np.dot(mat_a, mat_b))
print(np.matmul(mat_a, mat_b))
print(mat_a / mat_b)
print(np.divide(mat_a, mat_b))
print(mat_a ** mat_b)
print(np.power(mat_a, mat_b))

print(mat_a >= 4)
print((mat_a >= 1) & (mat_a <= 4))
print(np.trace(mat_b))

# DANE STATYSTYCZNE
print(mat_b.sum())
print(mat_b.min())
print(mat_b.max())
print(mat_b.std())
print(mat_b.mean(axis=1))
print(mat_b.mean(axis=0))

# RZUTOWANIE WYMIAROW
arr_50 = np.arange(50)
arr_reshaped = arr_50.reshape((10, 5))
print(arr_reshaped)

arr_50_resize = arr_50.copy()
arr_50_resize.resize((10, 5))
print(arr_50_resize)
print(arr_50.ravel())
# wniosek: ravel() zwraca splaszczona tablice jednowymiarowa

a5 = np.arange(5)
a4 = np.arange(4)
res_newaxis = a5[:, np.newaxis] + a4
print(res_newaxis)
# wniosek: newaxis pozwala dodac nowy sztuczny wymiar

# SORTOWANIE DANYCH
a_sort = np.random.randint(0, 100, [5, 5])
print(a_sort)
print(np.sort(a_sort, axis=1))
print(np.sort(a_sort, axis=0)[::-1])

b_woj = np.array([(1, 'MZ', 'mazowieckie'),
                  (2, 'ZP', 'zachodniopomorskie'),
                  (3, 'ML', 'małopolskie')])
b_woj_sorted = b_woj[np.argsort(b_woj[:, 1])]
print(b_woj_sorted)
nazwa_zp = b_woj[b_woj[:, 1] == 'ZP', 2][0]
print(nazwa_zp)

# ZADANIA PODSUMOWUJACE
# 1.
m_pod_1 = np.random.randint(0, 101, (10, 5))
print("\n ZAD 1 ")
print("suma przekatnej:", np.trace(m_pod_1))
print("wartosci przekatnej:", np.diag(m_pod_1))

# 2.
m_pod_2a = np.random.randn(5, 5)
m_pod_2b = np.random.randn(5, 5)
print("\n ZAD 2 ")
print("iloczyn elementowy tablic:\n", m_pod_2a * m_pod_2b)

# 3.
t1 = np.random.randint(1, 101, 15).reshape(3, 5)
t2 = np.random.randint(1, 101, 15).reshape(3, 5)
print("\n ZAD 3 ")
print("suma dwoch macierzy (po 5 kolumn):\n", t1 + t2)

# 4.
m_4x5 = np.random.randint(1, 10, (4, 5))
m_5x4 = np.random.randint(1, 10, (5, 4))
print("\n ZAD 4 ")
print("suma macierzy przez transpozycje:\n", m_4x5 + m_5x4.T)

# 5.
print("\n ZAD 5 ")
print("iloczyn kolumny 3 i 4:\n", m_4x5[:, 2] * m_4x5[:, 3])

# 6.
print("\n ZAD 6 ")
norm = np.random.normal(0, 1, (4, 4))
unif = np.random.uniform(0, 1, (4, 4))
 
for mat, name in zip([norm, unif], ["normalna", "jednostajna"]):
    print(name)
    print(f"  srednia={np.mean(mat):.2f}  std={np.std(mat):.2f}  var={np.var(mat):.2f}")
    print(f"  suma={np.sum(mat):.2f}  min={np.min(mat):.2f}  max={np.max(mat):.2f}\n")

# 7.
a_sq = np.random.randint(1, 5, (3, 3))
b_sq = np.random.randint(1, 5, (3, 3))
print(" ZAD 7 ")
print("a * b:\n", a_sq * b_sq)
print("dot(a, b):\n", np.dot(a_sq, b_sq))
# roznica: a*b wykonuje mnozenie na odpowiadajacych sobie pozycjach dot wykonuje typowe operacje algebry liniowej: wiersz x kolumna

# 8. 
mat_8 = np.arange(25).reshape(5, 5)
strided_view = as_strided(mat_8, shape=(3, 5), strides=mat_8.strides)
print("\n ZAD 8 ")
print(mat_8.strides)
print(strided_view)

# 9.
print("\n ZAD 9 ")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(np.vstack([a, b]))
print(np.stack([a, b]))
print(np.stack([a, b], axis=1))

# 10.
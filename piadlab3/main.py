import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

print("\n ZAD 1 ")
data_z1 = {
    'X': [10, 15, 10, 20, 15, 30],
    'Y': ['A', 'A', 'B', 'B', 'A', 'B']
}
df1 = pd.DataFrame(data_z1)
mean_X_by_Y = df1.groupby('Y')['X'].mean()
print(mean_X_by_Y)

print("\n ZAD 2 ")
y_counts = df1['Y'].value_counts()
print(y_counts)
y_counts_sorted = df1['Y'].value_counts(ascending=False)
print(y_counts_sorted)

print("\n ZAD 3 ")
file_path = 'autos.csv'
try:
    data_np = np.loadtxt(file_path, delimiter=',', dtype=str, skiprows=1)
    print(data_np[0][:5])
    
    data_pd = pd.read_csv(file_path, sep=',')
    print(data_pd.head(5))
except FileNotFoundError:
    data_pd = pd.DataFrame({
        'make': ['alfa-romero', 'alfa-romero', 'audi', 'audi', 'bmw', 'bmw'],
        'fuel-type': ['gas', 'gas', 'gas', 'diesel', 'gas', 'gas'],
        'length': [168.8, 168.8, 176.6, 177.3, 192.7, 192.7],
        'width': [64.1, 64.1, 66.2, 66.3, 71.4, 71.4],
        'city-mpg': [21, 21, 24, 18, 16, 16]
    })
# numpy.loadtxt wymusza jeden typ danych dla calej tablicy (np tekst), 
# natomiast pandas.read_csv jest znacznie wygodniejsze automatycznie wykrywa naglowki, 
# typy danych w kolumnach i ulatwia radzenie sobie z brakami (nan)

print("\n ZAD 4 ")
try:
    df = pd.read_csv(file_path, sep=',')
except FileNotFoundError:
    df = data_pd.copy()
    
print(df.head())
print(df.columns.tolist())
print(df.dtypes)
print(df.describe())

print("\n ZAD 5 ")
mean_city_mpg_by_make = df.groupby('make')['city-mpg'].mean().sort_values(ascending=False)
print(mean_city_mpg_by_make)

print("\n ZAD 6 ")
fuel_counts_by_make = df.groupby('make')['fuel-type'].value_counts().unstack(fill_value=0)
print(fuel_counts_by_make)

print("\n ZAD 7 ")
df_clean_7 = df.dropna(subset=['length', 'city-mpg'])
x = df_clean_7['length'].values
y = df_clean_7['city-mpg'].values
poly1_coeffs = np.polyfit(x, y, 1)
y_poly1_vals = np.polyval(poly1_coeffs, x)
print(poly1_coeffs)

print("\n ZAD 8 ")
poly2_coeffs = np.polyfit(x, y, 2)
y_poly2_vals = np.polyval(poly2_coeffs, x)
print(poly2_coeffs)
# model 2. stopnia (krzywa) lepiej oddaje zaleznosc miedzy zmiennymi niz 
# model liniowy, poniewaz pozwala uchwycic nieliniowy spadek wartosci city-mpg 
# wraz ze wzrostem dlugosci pojazdu

print("\n ZAD 9 ")
corr_coeff, p_value = stats.pearsonr(x, y)
print(corr_coeff)

print("\n ZAD 10 ")
plt.figure(figsize=(10, 6))
plt.scatter(x, y, color='grey', alpha=0.6, label='probki')
x_smooth = np.linspace(x.min(), x.max(), 100)
y_smooth_poly1 = np.polyval(poly1_coeffs, x_smooth)
y_smooth_poly2 = np.polyval(poly2_coeffs, x_smooth)
plt.plot(x_smooth, y_smooth_poly1, color='red', label='Model 1. stopnia', linewidth=2)
plt.plot(x_smooth, y_smooth_poly2, color='blue', label='Model 2. stopnia', linewidth=2)
plt.title('zaleznosc zuzycia paliwa (city-mpg) od dlugosci pojazdu (length)')
plt.xlabel('Length')
plt.ylabel('City-mpg')
plt.legend()
plt.grid(True)
plt.show()

# ZADANIA PODSUMOWUJACE
print("\n ZAD 11 ")
df_clean_11 = df.dropna(subset=['length'])
len_data = df_clean_11['length'].values
kde = stats.gaussian_kde(len_data)
x_eval = np.linspace(len_data.min() - 10, len_data.max() + 10, 200)
kde_vals = kde(x_eval)
plt.figure(figsize=(8, 5))
plt.hist(len_data, bins=20, density=True, alpha=0.5, color='orange', label='probki')
plt.plot(x_eval, kde_vals, color='darkred', linewidth=2, label='gestosc')
plt.title('estymacja gestosci prawdopodobienstwa - length')
plt.legend()
plt.grid(True)
plt.show()

print("\n ZAD 12 ")
df_clean_12 = df.dropna(subset=['length', 'width'])
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].hist(df_clean_12['length'], bins=15, color='teal', alpha=0.7)
ax[0].set_title('rozklad zmiennej Length')
ax[0].set_xlabel('Length')
ax[0].grid(True)
ax[1].hist(df_clean_12['width'], bins=15, color='purple', alpha=0.7)
ax[1].set_title('rozklad zmiennej Width')
ax[1].set_xlabel('Width')
ax[1].grid(True)
plt.tight_layout()
plt.show()

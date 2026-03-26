import pandas as pd
import numpy as np

print("\n ZAD 1 ")
dates = pd.date_range(start='2020-03-01', end='2020-03-05')
df1 = pd.DataFrame(np.random.randn(5, 3), index=dates, columns=['A', 'B', 'C'])
df1.index.name = 'data'
print(df1)
print(df1.dtypes)

print("\n ZAD 2 ")
df2 = pd.DataFrame(np.random.randn(20, 3), columns=['A', 'B', 'C'])
df2.index.name = 'id'
print(df2.head(3))
print(df2.tail(3))
print(df2.index.name)
print(df2.columns.tolist())
print(df2.values)
print(df2.sample(5))

print("\n ZAD 3 ")
print(df2['A'])
print(df2[['A', 'B']])
print(df2[['A', 'B']].values)

print("\n ZAD 4 ")
print(df2.iloc[:3, :2])
print(df2.iloc[5])
print(df2.iloc[[0, 5, 6, 7], [1, 2]])

print("\n ZAD 5 ")
print(df2.describe())
print(df2 > 0)
df_gt_zero = df2[df2 > 0]
print(df_gt_zero)
print(df2['A'][df2['A'] > 0])

print("\n ZAD 6 ")
print(df2.mean())
print(df2.mean(axis=1))

print("\n ZAD 7 ")
df_concat_1 = pd.DataFrame(np.random.randn(5, 3), columns=['A', 'B', 'C'])
df_concat_2 = pd.DataFrame(np.random.randn(5, 3), columns=['A', 'B', 'C'])
df_concatenated = pd.concat([df_concat_1, df_concat_2])
print(df_concatenated)
print(df_concatenated.T)

print("\n ZAD 8 ")
df_sorted_index = df1.sort_index(ascending=False)
print(df_sorted_index)
df_sorted_values = df1.sort_values(by='B', ascending=True)
print(df_sorted_values)

print("\n ZAD 9 ")
data = {
    'Day': ['Mon', 'Mon', 'Tue', 'Tue'],
    'Fruit': ['Apple', 'Banana', 'Apple', 'Banana'],
    'Sales': [10, 12, 9, 7]
}
df_sales = pd.DataFrame(data)
print(df_sales.groupby('Day')['Sales'].sum())
print(df_sales.groupby(['Day', 'Fruit'])['Sales'].sum())

print("\n ZAD 10 ")
df_mod = df_sorted_values.copy()
df_mod['B'] = 1
print(df_mod)
df_mod.iloc[1, 2] = 10
print(df_mod)
df_mod[df_mod < 0] = 0
print(df_mod)
# df['B'] = 1
# efekt: przypisuje wartosc 1 do calej kolumny B
# zmodyfikowane elementy: wszystkie wiersze w kolumnie B

# df.iloc[1,2] = 10
# efekt: zmienia wartosc konkretnej komorki na 10
# zmodyfikowane elementy: pojedyncza komorka znajdujaca sie w drugim wierszu (indeks 1) i trzeciej kolumnie (indeks 2)

# df[df < 0] = -df
# efekt: zamienia wszystkie wartosci ujemne na dodatnie (oblicza wartosc bezwzgledną)
# zmodyfikowane elementy: wszystkie komorki w calej tabeli, ktore zawieraly wartosci mniejsze od zera

# ZADANIA PODSUMOWUJACE
print("\n ZAD 11 ")
df_100 = pd.DataFrame(np.random.randn(100, 4), columns=['A', 'B', 'C', 'D'])
filtered_df = df_100[(df_100['A'] > 0) & (df_100['B'] < 0)]
print(filtered_df)
print(filtered_df.mean())

print("\n ZAD 12 ")
products = pd.DataFrame({
    'ProductID': [1, 2, 3, 4],
    'Name': ['Klawiatura', 'Myszka', 'Monitor', 'Słuchawki']
})
sales = pd.DataFrame({
    'ProductID': [2, 3, 3, 5],
    'Sales': [150, 800, 850, 300]
})
print(pd.merge(products, sales, on='ProductID', how='inner'))
print(pd.merge(products, sales, on='ProductID', how='left'))
print(pd.merge(products, sales, on='ProductID', how='right'))

print("\n ZAD 13 ")
pivot_data = pd.DataFrame({
    'Day': ['Mon', 'Mon', 'Tue', 'Tue', 'Wed', 'Mon'],
    'Product': ['A', 'B', 'A', 'B', 'A', 'A'],
    'Sales': [100, 150, 200, 130, 90, 50]
})
pivot_sum = pd.pivot_table(pivot_data, values='Sales', index='Product', columns='Day', aggfunc='sum', fill_value=0)
print(pivot_sum)
pivot_mean = pd.pivot_table(pivot_data, values='Sales', index='Product', columns='Day', aggfunc='mean')
print(pivot_mean)

print("\n ZAD 14 ")
df_idx = pd.DataFrame({
    'Kol1': [10, 20, 30],
    'Kol2': [40, 50, 60]
}, index=[101, 102, 103])
df_idx.index.name = 'id'
df_idx.index.name = 'nowe_id'
print(df_idx)
df_idx_set = df_idx.set_index('Kol1')
print(df_idx_set)
df_idx_reset = df_idx_set.reset_index()
print(df_idx_reset)

print("\n ZAD 15 ")
df_trans = pd.DataFrame(np.random.randint(1, 100, size=(5, 3)), columns=['A', 'B', 'C'])
df_trans['A_plus_B'] = df_trans['A'] + df_trans['B']
df_trans['Mean_ABC'] = df_trans[['A', 'B', 'C']].mean(axis=1)
df_normalized = df_trans[['A', 'B', 'C']].copy()
df_normalized = (df_normalized - df_normalized.mean()) / df_normalized.std()
df_normalized.columns = ['A_norm', 'B_norm', 'C_norm']
df_trans = pd.concat([df_trans, df_normalized], axis=1)
print(df_trans)
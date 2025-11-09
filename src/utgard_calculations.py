import numpy as np
from scipy.optimize import fsolve
import pandas as pd

def utgard_p_direct(n, k):
    """Вычисление p по прямой формуле"""
    def equation(p):
        t = n/k
        return (1 - t**(1/p))**2 + (1 - (1-t)**(1/p))**2 - 1
    return fsolve(equation, 0.5)[0]

def utgard_p_inverse(n, k):
    """Вычисление p по инверсной формуле"""
    def equation(p):
        theta = np.pi * n / (2*k)
        return (1 - np.cos(theta))**p + (1 - np.sin(theta))**p - 1
    return fsolve(equation, 0.5)[0]

def pythagorean_triple_p(a, b, c, method='inverse'):
    """Вычисление p для пифагоровой тройки"""
    if method == 'inverse':
        def equation(p):
            return (c-a)**p + (c-b)**p - c**p
    else:  # direct
        theta = np.arccos(a/c)
        def equation(p):
            t1 = (2*theta/np.pi)**(1/p)
            t2 = (1 - 2*theta/np.pi)**(1/p)
            return (1-t1)**2 + (1-t2)**2 - 1
    return fsolve(equation, 0.5)[0]

# Основные вычисления
radii = [7, 11, 13, 17, 19]
results = []

for R in radii:
    k = int(np.pi/2 * R) + 1
    for n in range(1, k):
        p_direct = utgard_p_direct(n, k)
        p_inverse = utgard_p_inverse(n, k)
        results.append({
            'R': R, 'n': n, 'k': k,
            'p_direct': p_direct,
            'p_inverse': p_inverse,
            'deviation': abs(p_direct - p_inverse)
        })

# Сохранение результатов
df = pd.DataFrame(results)
df.to_csv('utgard_p_values.csv', index=False)

# Пример для пифагоровой тройки
p_triple = pythagorean_triple_p(3, 4, 5)
print(f"P для тройки (3,4,5): {p_triple:.6f}")

print("\n=== СТАТИСТИКА ПО РАДИУСАМ ===")
for R in radii:
    p_vals = df[df['R'] == R]['p_inverse']
    print(f"R={R}: p_max = {p_vals.max():.6f}, p_min = {p_vals.min():.6f}")

print(f"\nСреднее p: {df['p_inverse'].mean():.6f} ± {df['p_inverse'].std():.2e}")
print(f"Константа Утгарда: {np.log(2)/np.log(2+np.sqrt(2)):.6f}")
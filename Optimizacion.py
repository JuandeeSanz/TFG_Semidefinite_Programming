# -*- coding: utf-8 -*-
"""
Created on Wed Feb  7 18:05:33 2024

@author: juand
"""

import os

import cvxpy as cp

from cvxpy import *

import numpy as np

from numpy import linalg as LA

# -----------------------------
# PROBLEMA SDP MATRIZ 3x3
# -----------------------------

# Declaramos la variable simétrica X de 3x3
X = cp.Variable((3,3),symmetric = True)

# Definimos el objetivo: minimizar X[1,2]
obj = cp.Minimize(X[1, 2])

# Definimos las restricciones
constraints = [0.1 <= X[0, 1], X[0, 1] <= 0.15, 0.3 <= X[0, 2], X[0, 2] <= 0.4]
constraints += [X[i, i] == 1.0 for i in range(3)]   # diagonal = 1
constraints += [X>>0]                               # X debe ser semidefinida positiva

# Construimos el problema
problem = cp.Problem(obj, constraints)

# Resolvemos con MOSEK
result = problem.solve(solver='MOSEK')

# Resultados
print('El número de iteraciones es: ', problem.solver_stats.num_iters)
print('El tiempo de resolución es: ', problem.solver_stats.solve_time)
print("El valor objetivo del problema es: ",problem.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(X.value)[0])
#print("La matriz resultante es: \n",X.value)
print("El tipo de solución es: ", problem.status)

# Segundo objetivo: maximizar X[0,2]
obj2 = cp.Maximize(X[0,2])
problem2 = Problem(obj2, constraints)
result2 = problem2.solve()

print("--------")
print('El número de iteraciones es: ', problem.solver_stats.num_iters)
print('El tiempo de resolución es: ', problem.solver_stats.solve_time)
print("El valor objetivo del problema es: ",problem2.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(X.value)[0])
#print("La matriz resultante es: \n",X.value)


# -----------------------------
# PROBLEMA DE LA TRAZA (SDP aleatorio)
# -----------------------------

# Definimos dimensiones
n = 30
p = 30
C = np.eye(n)
A = []
b = []
for i in range(p):
    A.append(np.random.randn(n, n))
    b.append(np.random.randn())

# Declaramos variable simétrica
X = cp.Variable((n,n), symmetric=True)

# Restricciones
constraints = [X >> 0]
constraints += [cp.trace(A[i] @ X) == b[i] for i in range(p)]

# Problema
prob = cp.Problem(cp.Minimize(cp.trace(C @ X)), constraints)
result = prob.solve()

print("The optimal value is", prob.value)


# -----------------------------
# PROBLEMA MÍNIMOS CUADRADOS (no SDP)
# -----------------------------

m = 3
n = 2
A = np.random.randn(m, n)
b = np.random.randn(m)

# Variable x
x = cp.Variable(n)

# Problema: mínimos cuadrados con restricciones
objective = cp.Minimize(cp.sum_squares(A @ x - b))
constraints = [0 <= x, x <= 1]
prob = cp.Problem(objective, constraints)
result = prob.solve()

print(x.value)


# -----------------------------
# PROBLEMA DE LA TRAZA (versión pequeña)
# -----------------------------

n = 3
p = 3
C = np.eye(n)
A = []
b = []
for i in range(p):
    A.append(np.random.randn(n, n))
    b.append(np.random.randn())

X = cp.Variable((n,n), symmetric=True)
constraints = [X >> 0]
constraints += [cp.trace(A[i] @ X) == b[i] for i in range(p)]
prob = cp.Problem(cp.Minimize(cp.trace(C @ X)), constraints)
result = prob.solve()

print("The optimal value is", prob.value)
print("A solution X is")
print(X.value)


# -----------------------------
# PROBLEMA MATRIZ DE COVARIANZA
# -----------------------------

X = cp.Variable((3,3),symmetric = True)
obj = cp.Minimize(X[0, 2])
constraints = [-0.2 <= X[0, 1], X[0, 1] <= -0.1, 0.4 <= X[1, 2], X[1, 2] <= 0.5]
constraints += [X[i, i] == 1 for i in range(3)]
constraints += [X>>0]

problem = Problem(obj, constraints)
result = problem.solve()

print("El valor objetivo del problema es: ",problem.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(X.value)[0])
print("La matriz resultante es: \n",X.value)
print("El tipo de solución es: ", problem.status)

obj2 = cp.Maximize(X[0,2])
problem2 = Problem(obj2, constraints)
result2 = problem2.solve()

print("--------")
print("El valor objetivo del problema es: ",problem2.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(X.value)[0])
print("La matriz resultante es: \n",X.value)


# -----------------------------
# PROBLEMA: Encontrar el menor a tal que X sea SDP
# -----------------------------

a = cp.Variable()
X = cp.bmat([[1,a,a,a],
             [a,1,a,a],
             [a,a,1,a],
             [a,a,a,1]])

constraints = [X>>0]
prob = cp.Problem(cp.Minimize(a),constraints)
prob.solve()

print(X.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(X.value)[0])


# -----------------------------
# PROBLEMA: vectores unitarios (condición a+b+c >= 2)
# -----------------------------

a = cp.Variable()
b = cp.Variable()
c = cp.Variable()

A = cp.bmat([[1,a,b],
            [a,1,c],
            [b,c,1]])

print("-------")
cp.Problem(cp.Minimize(a),[A>>0, a + b + c >=2]).solve()

print(a.value)
print(b.value)
print(c.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])

setattr(A, "[0,0]" , 2)

print("-------")
cp.Problem(cp.Minimize(a),[A>>0, a + b + c >=2]).solve()

print(a.value)
print(b.value)
print(c.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])


# -----------------------------
# PROBLEMA SDP inventado
# -----------------------------

a = cp.Variable()
b = cp.Variable()
c = cp.Variable()

A = cp.bmat([[1,a+b,b],
             [a+b,a+2*c,a-c],
             [b,a-c,b]])

obj = cp.Minimize(a+2*b-3*c)
constraints = [A>>0, -2*a+3*b-c==0, 6*a+4*b+c>=0]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

if (problem.status == 'optimal'):
    print(a.value, b.value, c.value)
    print(-2*a.value + 3*b.value - c.value)
    print(6*a.value + 4*b.value + c.value)
    print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])
    print(A.value)
    print("El valor objetivo es: ", problem.value)
else:
    print("El tipo de solución es: ", problem.status)


# -----------------------------
# PROBLEMA Optimización lineal
# -----------------------------

a = cp.Variable()
b = cp.Variable()
obj = cp.Minimize(2*a+3*b)
constraints = [a+b==4, 2*a+5*b<=10, a>=0,b>=0]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

if (problem.status == 'optimal'):
    print("El tipo de solución es: ", problem.status)
    print(a.value, b.value)
    print(problem.value)
else:
    print("El tipo de solución es: ", problem.status)


# -----------------------------
# PROBLEMA Minimizar traza
# -----------------------------

a = cp.Variable()
b = cp.Variable()
c = cp.Variable()
A = cp.bmat([[1,c,b],
             [c,1-2*a,4],
             [b,4,1+a]])
obj = cp.Minimize(trace(A))
constraints = [0<=a, a<=1, a+b==1,a+c==1.5,b+c>=1]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El problema es:", problem.status)
print("El valor de a es:", a.value)
print("El valor de b es:", b.value)
print("El valor de c es:", c.value)
print("Valor de la traza", problem.value)


# -----------------------------
# PROBLEMA Minimizar mayor autovalor
# -----------------------------

a = cp.Variable()
t = cp.Variable()
A = cp.bmat([[1,1,2],
             [1,1-2*a,4],
             [2,4,1+a]])
obj = cp.Minimize(t)
constraints = [t*np.eye(3)-A>>0]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de t es:", problem.value, t.value)
print(a.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])


# -----------------------------
# Otro PROBLEMA Minimizar mayor autovalor
# -----------------------------

a = cp.Variable()
t = cp.Variable()
A = cp.bmat([[1-2*a,0,0],
             [0,1-0.5*a,0],
             [0,0,1-a]])
obj = cp.Minimize(t)
constraints = [t*np.eye(3)-A>>0,a>=-1,a<=1]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de t es:", problem.value, t.value)
print("El valor de a es:", a.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])


# -----------------------------
# PROBLEMA Minimizar mayor autovalor con varias variables
# -----------------------------

a = cp.Variable()
b = cp.Variable()
c = cp.Variable()
d = cp.Variable()
t = cp.Variable()
A = cp.bmat([[1+4*a,b,c],
             [b,1-2*d,4],
             [c,4,1+a]])
obj = cp.Minimize(t)
constraints = [t*np.eye(3)-A>>0,a>=-1,a<=1,b>=1,0<=c,c<=1,d>=0,d<=2,a+b>=2]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de t es:", problem.value)
print("El valor de a,b,c,d:", a.value, b.value, c.value, d.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])
print('El número de iteraciones es: ', problem.solver_stats.num_iters)
print('El tiempo de resolución es: ', problem.solver_stats.solve_time)


# -----------------------------
# DISPERSIÓN
# -----------------------------

a = cp.Variable()
b = cp.Variable()
c = cp.Variable()
d = cp.Variable()
t = cp.Variable()
z = cp.Variable()
s = cp.Variable()
A = cp.bmat([[1+4*a,b,c],
             [b,1-2*d,4],
             [c,4,1+a]])
obj = cp.Minimize(t)
constraints = [s*np.eye(3)-A>>0,A-z*np.eye(3)>>0,a>=-1,a<=1,b>=1,0<=c,c<=1,d>=0,d<=2,a+b>=2,t>=s-z]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de t es:", problem.value)
print("El valor de a,b,c,d:", a.value, b.value, c.value, d.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])
print('El número de iteraciones es: ', problem.solver_stats.num_iters)
print('El tiempo de resolución es: ', problem.solver_stats.solve_time)


# -----------------------------
# CONVERGENCIA DE SISTEMAS LINEALES (versión 1)
# -----------------------------

x = cp.Variable()
t = cp.Variable()
A = cp.bmat([[z,0,t,1-x],
             [0,z,2-x,0],
             [t,2-x,z,0],
             [1-x,0,0,z]])
obj = cp.Minimize()
constraints = [A>>0,12>=t,t>=0.5,x>=1]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de z,t,x:", problem.value, t.value, x.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])


# -----------------------------
# CONVERGENCIA DE SISTEMAS LINEALES (versión 2)
# -----------------------------

x = cp.Variable()
t = cp.Variable()
A = cp.bmat([[1,0,t,1-x],
             [0,1,2-x,0],
             [t,2-x,1,0],
             [1-x,0,0,1]])
obj = cp.Maximize(0.8*t + 0.2*x)
constraints = [A>>0,12>=t,t>=0,x>=0]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print(problem.status)
print("El valor de t,x:", t.value, x.value)
print("El valor objetivo:", problem.value)
print("El valor de z es: ", z.value)
print("Los autovalores asociados a la matriz resultante son: ",LA.eig(A.value)[0])


# -----------------------------
# NORMA ESPECTRAL
# -----------------------------

x = cp.Variable()
t = cp.Variable()
A = cp.bmat([[t,0,1+x,1],
             [0,t,3,x],
             [1+x,3,t,0],
             [1,x,0,t]])
obj = cp.Minimize(t)
constraints = [A>>0]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de t es:", t.value)
print("El valor de x es:", x.value)


# -----------------------------
# COMPLETACIÓN DE MATRICES
# -----------------------------

a = cp.Variable()
b = cp.Variable()
c = cp.Variable()
d = cp.Variable()
e = cp.Variable()
f = cp.Variable()

A = cp.bmat([[5,a,b],
             [-3,4,c],
             [d,e,f]])

obj = cp.Minimize(a+b+c+d+e+f+6)
constraints = [A>>0]
problem = cp.Problem(obj,constraints)
result = problem.solve(solver='MOSEK')

print("El valor de la suma es:", problem.value)
print(a.value, b.value, c.value, d.value, e.value, f.value)

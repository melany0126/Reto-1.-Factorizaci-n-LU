"""main.py
Implementación en Python puro de descomposición LU (con o sin pivoteo) y ejemplo de uso.

Funciones principales:
- lu_decomposition(A, pivot=True): devuelve P, L, U donde P es la permutación (lista),
  L y U son matrices (listas de listas) tales que P*A = L*U.
- lu_solve(P, L, U, b): resuelve Ax=b usando las matrices devueltas por lu_decomposition.
- ejemplos y pruebas básicas en la sección __main__.

No requiere dependencias externas.
"""
from copy import deepcopy

def lu_decomposition(A, pivot=True, tol=1e-12):
    """Realiza la descomposición LU de la matriz A (lista de listas) usando eliminación de Gauss.

    Si pivot es True, realiza pivoteo parcial por filas y devuelve la permutación P
    como una lista de índices tal que P*A es la matriz permutada.

    Devuelve (P, L, U):
    - P: lista de índices (permuta de filas) de longitud n
    - L: matriz triangular inferior con 1s en la diagonal
    - U: matriz triangular superior

    L y U son nuevas matrices (listas de listas) de floats.
    """
    n = len(A)
    if any(len(row) != n for row in A):
        raise ValueError("La matriz A debe ser cuadrada")

    # Copia profunda y conversión a float
    U = deepcopy(A)
    U = [[float(x) for x in row] for row in U]
    L = [[0.0]*n for _ in range(n)]
    P = list(range(n))  # permutación representada por lista de índices

    for k in range(n):
        # Pivoteo parcial
        if pivot:
            max_row = max(range(k, n), key=lambda i: abs(U[i][k]))
            if abs(U[max_row][k]) < tol:
                raise ValueError("Matriz singular o casi singular (pivote ~ 0)")
            if max_row != k:
                U[k], U[max_row] = U[max_row], U[k]
                P[k], P[max_row] = P[max_row], P[k]
                # también intercambiamos filas previas de L (columnas < k)
                for j in range(k):
                    L[k][j], L[max_row][j] = L[max_row][j], L[k][j]
        else:
            if abs(U[k][k]) < tol:
                raise ValueError("Matriz singular o pivote nulo sin pivoteo")

        # Eliminación
        for i in range(k+1, n):
            factor = U[i][k] / U[k][k]
            L[i][k] = factor
            for j in range(k, n):
                U[i][j] -= factor * U[k][j]

    # Diagonal de L en 1s
    for i in range(n):
        L[i][i] = 1.0

    return P, L, U


def apply_permutation(P, b):
    """Aplica la permutación P (lista de índices) a un vector o a las filas de una matriz b."""
    if isinstance(b[0], list):
        return [b[i] for i in P]
    else:
        return [b[i] for i in P]


def forward_substitution(L, b):
    """Resuelve Ly=b con L triangular inferior (1s en diagonal)."""
    n = len(L)
    y = [0.0]*n
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[i][j]*y[j]
        y[i] = s / L[i][i]
    return y


def backward_substitution(U, y):
    """Resuelve Ux=y con U triangular superior."""
    n = len(U)
    x = [0.0]*n
    for i in range(n-1, -1, -1):
        s = y[i]
        for j in range(i+1, n):
            s -= U[i][j]*x[j]
        if abs(U[i][i]) < 1e-12:
            raise ValueError("Matriz singular en backward_substitution")
        x[i] = s / U[i][i]
    return x


def lu_solve(P, L, U, b):
    """Resuelve Ax=b usando la descomposición P,L,U donde P representa la permutación."""
    pb = apply_permutation(P, b)
    y = forward_substitution(L, pb)
    x = backward_substitution(U, y)
    return x


def pretty_print_matrix(M, name=None):
    if name:
        print(f"{name} =")
    for row in M:
        print("  ", [round(v, 6) for v in row])


if __name__ == '__main__':
    # Ejemplo de uso y prueba simple
    A = [
        [4, 3, 0],
        [3, 4, -1],
        [0, -1, 4]
    ]
    b = [24, 30, -24]

    print("Matriz A:")
    pretty_print_matrix(A)
    print("Vector b:", b)

    P, L, U = lu_decomposition(A, pivot=True)
    print("\nPermutación P (lista de índices):", P)
    pretty_print_matrix(L, name='L')
    pretty_print_matrix(U, name='U')

    x = lu_solve(P, L, U, b)
    print("\nSolución x:", [round(v, 6) for v in x])

    # Verificación: calcula A*x y comprueba que es cercano a b
    def mat_vec(A, x):
        return [sum(A[i][j]*x[j] for j in range(len(x))) for i in range(len(A))]

    Ax = mat_vec(A, x)
    print("A*x =", [round(v, 6) for v in Ax])
    print("b    =", [round(v, 6) for v in b])

    # Si se quiere usar desde la línea de comandos, se podrían añadir opciones adicionales.

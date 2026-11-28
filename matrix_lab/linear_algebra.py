"""Basic vector and matrix operations used in the assignment."""


def dot_product(a, b):
    if len(a) != len(b):
        raise ValueError("Both vectors should have the same length.")

    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def cosine_similarity(a, b):
    import math

    if len(a) != len(b):
        raise ValueError("Both vectors should have the same length.")

    length_a = math.sqrt(dot_product(a, a))
    length_b = math.sqrt(dot_product(b, b))

    if length_a == 0 or length_b == 0:
        raise ValueError("Cosine similarity cannot be calculated for a zero vector.")

    return dot_product(a, b) / (length_a * length_b)


def matrix_multiply(a, b):
    if not a or not b:
        raise ValueError("Matrices should not be empty.")

    rows_a = len(a)
    cols_a = len(a[0])
    rows_b = len(b)
    cols_b = len(b[0])

    if any(len(row) != cols_a for row in a):
        raise ValueError("Rows in the first matrix must have equal lengths.")
    if any(len(row) != cols_b for row in b):
        raise ValueError("Rows in the second matrix must have equal lengths.")
    if cols_a != rows_b:
        raise ValueError("Number of columns in A must equal rows in B.")

    result = [[0.0 for _ in range(cols_b)] for _ in range(rows_a)]

    for i in range(rows_a):
        for j in range(cols_b):
            for k in range(cols_a):
                result[i][j] += a[i][k] * b[k][j]

    return result


def show_examples():
    import numpy as np

    print("\n1. BASIC LINEAR ALGEBRA")

    a = [2, 4, 1]
    b = [1, 3, 2]
    print("Dot product:", dot_product(a, b))
    print("Cosine similarity:", round(cosine_similarity(a, b), 4))

    first = [[1, 2, 3], [4, 5, 6]]
    second = [[7, 8], [9, 10], [11, 12]]

    own_answer = np.array(matrix_multiply(first, second))
    numpy_answer = np.matmul(np.array(first), np.array(second))

    print("Our matrix multiplication:")
    print(own_answer)
    print("Same as np.matmul:", np.allclose(own_answer, numpy_answer))

    normal = np.array([[4.0, 2.0], [1.0, 3.0]])
    print("Determinant:", round(float(np.linalg.det(normal)), 2))
    print("Inverse:")
    print(np.linalg.inv(normal))

    singular = np.array([[1.0, 2.0], [2.0, 4.0]])
    try:
        print(np.linalg.inv(singular))
    except np.linalg.LinAlgError:
        print("This matrix is singular, so it does not have an inverse.")

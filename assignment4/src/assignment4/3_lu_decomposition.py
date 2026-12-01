"""QUESTION 3: Find L and U by eliminating numbers below the diagonal."""

import numpy as np  # NumPy stores and multiplies matrices.

# This is the 3x3 matrix A from the question: 3 rows, 3 columns.
A = np.array([
    [2, 1, 1],
    [4, 3, 3],
    [8, 7, 9],
], dtype=float)

# LU decomposition means we want TWO matrices that multiply to give A:
#                         A = L @ U
#   L = "lower triangular": everything ABOVE the diagonal is zero.
#   U = "upper triangular": everything BELOW the diagonal is zero.
# The question also says the main diagonal of L must be all 1s.
# The "diagonal" runs from top left to bottom right.

# Start U as a copy of A. We will turn it into upper triangular form
# using the same row subtraction steps from first-year linear algebra.
U = A.copy()

# Start L as the identity matrix (1s on diagonal, 0s elsewhere).
# L will remember HOW MUCH of each row we subtracted from another row.
L = np.eye(3)

# Important Python reminder: the first row/column is numbered 0, not 1.
# U[1, 0] means row 2, column 1.
# U[1, :] means ALL of row 2. This lets us change a whole row at once.

# STEP 1: Get rid of the 4 in row 2, column 1.
# The top-left value is 2. Since 4 / 2 = 2, subtract 2 x row 1
# from row 2: [4,3,3] - 2*[2,1,1] = [0,1,1].
# Save that multiplier (2) in L at the same below-diagonal position.
L[1, 0] = U[1, 0] / U[0, 0]
U[1, :] = U[1, :] - L[1, 0] * U[0, :]

# STEP 2: Get rid of the 8 in row 3, column 1.
# 8 / 2 = 4, so subtract 4 x row 1 from row 3:
# [8,7,9] - 4*[2,1,1] = [0,3,5]. Store the 4 in L.
L[2, 0] = U[2, 0] / U[0, 0]
U[2, :] = U[2, :] - L[2, 0] * U[0, :]

# STEP 3: Get rid of the 3 in row 3, column 2.
# The number above it is now 1. So 3 / 1 = 3.
# Subtract 3 x row 2 from row 3:
# [0,3,5] - 3*[0,1,1] = [0,0,2]. Store the 3 in L.
L[2, 1] = U[2, 1] / U[1, 1]
U[2, :] = U[2, :] - L[2, 1] * U[1, :]

# We are done! U has zeros below the diagonal, and L contains
# the multipliers 2, 4, and 3 below its diagonal.
print("Original A:\n", A)
print("\nLower triangular L:\n", L)
print("\nUpper triangular U:\n", U)

# Final check: @ means matrix multiplication, so L @ U should equal A.
# np.allclose allows for tiny rounding errors when checking numbers.
print("\nL @ U:\n", L @ U)
print("\nDoes L @ U equal A?", np.allclose(L @ U, A))

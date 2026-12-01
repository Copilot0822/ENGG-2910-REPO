"""QUESTION 2: Use QR decomposition to find the best-fit movie-hours formula."""

import numpy as np  # NumPy can multiply matrices and solve equations.

# A matrix is just a rectangular grid of numbers.
# Each ROW below is one person.
# Column 1 is the number of Sci-Fi movies; column 2 is Action movies.
# So X has 3 rows and 2 columns (called a "3 by 2" matrix).
X = np.array([
    [1, 0],  # Alice:   1 Sci-Fi, 0 Action
    [2, 1],  # Bob:     2 Sci-Fi, 1 Action
    [2, 2],  # Charlie: 2 Sci-Fi, 2 Action
], dtype=float)

# y contains the ACTUAL hours watched by Alice, Bob, and Charlie.
y = np.array([3, 2, 7], dtype=float)

# We want a formula like this:
#   predicted hours = beta1 * (Sci-Fi movies) + beta2 * (Action movies)
# The unknowns beta1 and beta2 are the numbers we need to find.
# In matrix form, that is: X @ beta = y.
# But 3 people give 3 equations for only 2 unknowns, and these
# particular equations do NOT all agree. No perfect answer exists.
# OLS (ordinary least squares) finds the answer with the smallest
# TOTAL SQUARED prediction error instead.

# QR decomposition splits X into two matrices: X = Q @ R.
#   Q has columns that are at right angles and have length 1.
#   R is "upper triangular": everything BELOW its diagonal is zero.
# We use "reduced" so Q is 3x2 and R is 2x2, without extra columns.
Q, R = np.linalg.qr(X, mode="reduced")

print("Original matrix X:\n", X)
print("\nMatrix Q:\n", Q)
print("\nMatrix R:\n", R)

# Check that multiplying Q and R really gets us back to X.
# @ = matrix multiplication. np.allclose checks if numbers are
# almost equal (allowing tiny rounding differences from the computer).
print("\nDoes Q @ R give X?", np.allclose(Q @ R, X))

# Here is the matrix math for the BEST-FIT answer:
#   X @ beta is approximately y
#   (Q @ R) @ beta is approximately y   [because X = Q @ R]
#   R @ beta = Q.T @ y                  [the least-squares solution]
#
# Q.T means "transpose": flip Q so its rows become columns.
# Because Q's columns have length 1 and are at right angles,
# Q.T @ y extracts the part of y that the model can actually fit.
# Now we only have a 2x2 system to solve for beta1 and beta2.
right_side = Q.T @ y
beta = np.linalg.solve(R, right_side)
# np.linalg.solve(R, right_side) means: find beta so R @ beta = right_side.

print("\nQ.T @ y =", right_side)
print("Best-fit beta [beta1, beta2] =", beta)
print("Beta1 (Sci-Fi) =", beta[0])
print("Beta2 (Action) =", beta[1])

# Use our new formula to predict the hours for all three users.
predicted = X @ beta

# Error means "actual hours minus predicted hours".
# Squaring errors makes negative and positive errors both count.
errors = y - predicted
print("\nPredicted hours =", predicted)
print("Errors (actual - predicted) =", errors)
print("Total squared error =", np.sum(errors ** 2))

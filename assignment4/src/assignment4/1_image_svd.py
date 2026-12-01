"""QUESTION 1: Make three smaller-detail versions of a grayscale image using SVD."""

import numpy as np                 # NumPy works with matrices (grids of numbers).
import matplotlib.pyplot as plt    # Matplotlib displays images side by side.
from PIL import Image              # Pillow opens and saves image files.

# Put your CourseLink image in the same folder as this script.
# Change "image.jpg" to the actual filename (for example, "photo.png").
image_file = "Mona_Lisa_bw_square.jpeg"

# Read the picture and turn it into grayscale.
# "L" means grayscale: every pixel has ONE brightness number.
# Black = 0, white = 255, and grey is somewhere in between.
# np.array turns those pixels into a matrix: rows x columns of numbers.
A = np.array(Image.open(image_file).convert("L"), dtype=float)

# SVD means "singular value decomposition".
# It splits our big image matrix A into THREE matrices:
#
#                    A = U @ Sigma @ VT
#
# The @ symbol means MATRIX MULTIPLICATION (not normal multiplication).
# U and VT describe patterns in the image.
# Sigma says how IMPORTANT each pattern is: bigger numbers = more important.
#
# NumPy gives us "s" instead of a giant Sigma matrix.
# "s" is just the numbers that would be on Sigma's DIAGONAL.
# They come in order from largest (most important) to smallest.
# full_matrices=False avoids making extra rows/columns we do not need.
U, s, VT = np.linalg.svd(A, full_matrices=False)

# Print every diagonal number from the ORIGINAL Sigma.
# Normally NumPy shortens long arrays with "..."; this stops that.
np.set_printoptions(threshold=np.inf)
print("Diagonal values of the original Sigma matrix:")
print(s)

# "k" = how many important patterns we decide to KEEP.
# More patterns -> better picture, but less compression.
# Fewer patterns -> less detail, but more compression.
k_values = [100, 20, 2]
labels = ["Low compression", "Medium compression", "Extreme compression"]

# Make a figure with 1 row and 3 spaces for the pictures.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for k, label, ax in zip(k_values, labels, axes):
    # A small image might not even have 100 singular values.
    if k > len(s):
        raise ValueError(f"Image is too small to use k = {k}.")

    # A[:, :k] means "ALL rows, but only the FIRST k columns".
    # A[:k, :] means "only the FIRST k rows, but ALL columns".
    # Python starts counting at 0, so :k takes exactly k entries.
    U_k = U[:, :k]           # Keep the first k columns of U.
    Sigma_k = np.diag(s[:k]) # Put the biggest k values on a diagonal.
    VT_k = VT[:k, :]         # Keep the first k rows of VT.

    # Multiply the three smaller matrices to rebuild the image.
    # If the original image has m rows and n columns, their sizes are:
    #   U_k      = m x k
    #   Sigma_k  = k x k
    #   VT_k     = k x n
    # The inside sizes match, so the answer is m x n (an image again).
    compressed = U_k @ Sigma_k @ VT_k

    # SVD sometimes produces values like -0.01 or 255.01.
    # Pixels must be whole numbers from 0 to 255, so fix those values.
    compressed = np.clip(compressed, 0, 255).astype(np.uint8)

    # Turn the matrix back into a picture and save a separate PNG file.
    output_file = f"compressed_k{k}.png"
    Image.fromarray(compressed).save(output_file)
    print("Saved:", output_file)

    # Open the SAVED file to show it in its spot on the comparison plot.
    ax.imshow(Image.open(output_file), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{label} (k = {k})")
    ax.axis("off")  # No need to show x and y number scales on a photo.

# Save the 3-picture comparison as well, and open the plot window.
plt.tight_layout()
plt.savefig("compressed_comparison.png")
plt.show()

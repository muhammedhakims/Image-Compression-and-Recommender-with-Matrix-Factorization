# Day 4 - Matrix Intelligence Lab

I split the assignment into a few files so each part is easier to follow and change.

There are two demos here:
1. Compressing a generated grayscale image with SVD.
2. Predicting missing customer ratings with matrix factorization.

I also included the basic vector and matrix operations asked for in the task.

## Folder layout

```text
Matrix_Intelligence_Lab/
|
|-- matrix_lab/
|   |-- __init__.py
|   |-- __main__.py
|   |-- linear_algebra.py
|   |-- image_compression.py
|   |-- recommender.py
|
|-- matrix_lab_outputs/
|-- requirements.txt
|-- README.md
```

## What each Python file does

- `linear_algebra.py` has my dot product, cosine similarity and matrix multiplication functions. It also checks the multiplication result against `np.matmul` and shows determinant/inverse examples.
- `image_compression.py` creates a fabric-like grayscale pattern and compresses it using ranks 5, 20 and 50.
- `recommender.py` creates a small rating matrix, trains the factor model and predicts ratings that were missing.
- `__main__.py` runs the three parts in order.

## Run it

Use Python 3.9 or newer.

On Windows:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m matrix_lab
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m matrix_lab
```

The plots are saved in `matrix_lab_outputs`.

## A little about the methods

### SVD

For an image matrix, SVD writes the matrix as:

\[
A = U\Sigma V^T
\]

Instead of keeping every singular value, I keep only the first `k` values. This gives a smaller approximation of the image:

\[
A_k = U_k\Sigma_kV_k^T
\]

I tried ranks 5, 20 and 50. Lower rank means fewer stored values, but the image can lose details. Higher rank usually gives a closer reconstruction.

The compression ratio in the output is based on the number of values stored in the low-rank representation. It is an estimate of storage reduction, not a measurement of the PNG file size.

### Recommendation model

The rating estimate is:

\[
\hat r_{ui} = \mu + b_u + b_i + p_u^Tq_i
\]

`P` stores the learned customer factors and `Q` stores the learned product factors. In this example, each customer and product has three factor values. The factors are not named features like price or colour; the model learns combinations from the rating patterns.

I kept some known ratings out of training and used them to calculate RMSE. That gives a more useful check than testing only on the ratings the model already saw.

## Sample output from my run

```text
1. BASIC LINEAR ALGEBRA
Dot product: 16.0
Cosine similarity: 0.9331
Our matrix multiplication:
[[ 58.  64.]
 [139. 154.]]
Same as np.matmul: True
Determinant: 10.0
This matrix is singular, so it does not have an inverse.

2. SVD IMAGE COMPRESSION
Rank | RMSE   | Relative error | Compression ratio
   5 | 0.0578 | 0.1081         | 11.95:1
  20 | 0.0270 | 0.0506         | 2.99:1
  50 | 0.0153 | 0.0287         | 1.20:1

3. CUSTOMER-PRODUCT RECOMMENDER
Matrix size: (10, 8)
Training ratings: 52
Held-out ratings: 12
Naturally missing ratings: 16
Held-out RMSE: 0.9630

Finished. Check the matrix_lab_outputs folder for the plots.
```

The exact numbers can change a little with different numerical library versions.

## My observation

For the generated image, rank 5 gives the biggest storage saving but the error is higher. Rank 50 looks closer to the original but does not save as much. Rank 20 is a decent middle option for this example.

The recommender is only trained on a tiny generated dataset, so its RMSE should not be treated as real retail performance. It is mainly to show how the factor matrices can estimate missing ratings.

## Limitations

- The image is generated in code, not taken from a real product catalogue.
- The rating dataset is small and synthetic.
- A new customer or product with no ratings would need a cold-start solution.
- This example uses a simple SGD loop; a real recommendation platform would need more data and testing.

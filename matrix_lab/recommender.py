"""A small customer-product rating prediction example using factorization."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def create_ratings(seed=42):
    rng = np.random.default_rng(seed)

    customer_preferences = rng.normal(0, 0.8, (10, 3))
    product_features = rng.normal(0, 0.8, (8, 3))
    scores = 3.4 + customer_preferences @ product_features.T
    ratings = np.clip(
        np.rint(scores + rng.normal(0, 0.35, (10, 8))), 1, 5
    ).astype(float)

    known_mask = rng.random((10, 8)) > 0.18
    known_positions = np.argwhere(known_mask)
    rng.shuffle(known_positions)

    # Keep some known ratings aside so we can test the model fairly.
    holdout_count = max(8, int(0.20 * len(known_positions)))
    test_positions = known_positions[:holdout_count]
    train_mask = known_mask.copy()

    for user, item in test_positions:
        train_mask[user, item] = False

    return ratings, known_mask, train_mask, test_positions


def train_factors(ratings, train_mask, factor_count=3, epochs=1800,
                  learning_rate=0.012, regularization=0.035, seed=7):
    rng = np.random.default_rng(seed)
    user_count, item_count = ratings.shape

    average = float(np.mean(ratings[train_mask]))
    user_bias = np.zeros(user_count)
    item_bias = np.zeros(item_count)
    user_factors = rng.normal(0, 0.12, (user_count, factor_count))
    item_factors = rng.normal(0, 0.12, (item_count, factor_count))
    training_rows = np.argwhere(train_mask)

    for _ in range(epochs):
        rng.shuffle(training_rows)

        for user, item in training_rows:
            estimate = (
                average + user_bias[user] + item_bias[item]
                + np.dot(user_factors[user], item_factors[item])
            )
            error = ratings[user, item] - estimate

            old_user = user_factors[user].copy()

            user_bias[user] += learning_rate * (
                error - regularization * user_bias[user]
            )
            item_bias[item] += learning_rate * (
                error - regularization * item_bias[item]
            )
            user_factors[user] += learning_rate * (
                error * item_factors[item]
                - regularization * user_factors[user]
            )
            item_factors[item] += learning_rate * (
                error * old_user - regularization * item_factors[item]
            )

    return average, user_bias, item_bias, user_factors, item_factors


def run_recommender_demo(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n3. CUSTOMER-PRODUCT RECOMMENDER")

    ratings, known_mask, train_mask, test_positions = create_ratings()
    model = train_factors(ratings, train_mask)
    average, user_bias, item_bias, user_factors, item_factors = model

    # P contains customer preferences; Q contains product features.
    predictions = (
        average + user_bias[:, None] + item_bias[None, :]
        + user_factors @ item_factors.T
    )
    predictions = np.clip(predictions, 1, 5)

    actual = np.array([ratings[u, i] for u, i in test_positions])
    estimated = np.array([predictions[u, i] for u, i in test_positions])
    rmse = float(np.sqrt(np.mean((actual - estimated) ** 2)))

    missing = np.argwhere(~known_mask)
    visible = np.where(known_mask, ratings, 0)

    print("Matrix size:", ratings.shape)
    print("Training ratings:", int(train_mask.sum()))
    print("Held-out ratings:", len(test_positions))
    print("Naturally missing ratings:", len(missing))
    print(f"Held-out RMSE: {rmse:.4f}")
    print("\nRatings matrix (0 means no rating was available):")
    print(visible.astype(int))
    print("\nPredicted ratings:")
    print(np.round(predictions, 2))

    print("\nA few predictions for missing entries:")
    for user, item in missing[:5]:
        print(f"Customer {user + 1}, Product {item + 1}: "
              f"{predictions[user, item]:.2f} / 5")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    first = axes[0].imshow(visible, cmap="viridis", vmin=0, vmax=5, aspect="auto")
    axes[0].set_title("Ratings we started with")
    axes[0].set_xlabel("Product")
    axes[0].set_ylabel("Customer")
    fig.colorbar(first, ax=axes[0], label="Rating")

    second = axes[1].imshow(
        predictions, cmap="viridis", vmin=1, vmax=5, aspect="auto"
    )
    axes[1].set_title("Ratings predicted by the model")
    axes[1].set_xlabel("Product")
    axes[1].set_ylabel("Customer")
    fig.colorbar(second, ax=axes[1], label="Predicted rating")

    fig.tight_layout()
    fig.savefig(output_dir / "retail_rating_heatmaps.png", dpi=150)
    plt.close(fig)

    print("\nP is a 10 x 3 customer factor matrix.")
    print("Q is an 8 x 3 product factor matrix.")
    print("P multiplied by Q transpose gives the learned compatibility scores.")
    print("The three columns are hidden preference/features learned from ratings.")
    return rmse

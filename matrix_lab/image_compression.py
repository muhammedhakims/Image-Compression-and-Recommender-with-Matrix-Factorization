"""Generate a grayscale image and test SVD compression at different ranks."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def make_image(size=120, seed=42):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]

    # A simple fabric-like pattern made from waves and a little random noise.
    pattern = (
        0.5
        + 0.20 * np.sin((x + y) * 0.22)
        + 0.15 * np.cos((x - y) * 0.16)
        + 0.12 * np.sin(np.sqrt((x - 60) ** 2 + (y - 60) ** 2) * 0.28)
    )
    pattern += rng.normal(0, 0.035, (size, size))
    return np.clip(pattern, 0, 1)


def compress_image(image, rank):
    u, singular_values, vt = np.linalg.svd(image, full_matrices=False)
    result = (u[:, :rank] * singular_values[:rank]) @ vt[:rank, :]
    return np.clip(result, 0, 1)


def run_image_demo(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n2. SVD IMAGE COMPRESSION")

    original = make_image()
    u, singular_values, vt = np.linalg.svd(original, full_matrices=False)
    ranks = [5, 20, 50]
    results = []

    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    axes[0].imshow(original, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[0].axis("off")

    total_pixels = original.size

    for ax, rank in zip(axes[1:], ranks):
        reconstructed = (u[:, :rank] * singular_values[:rank]) @ vt[:rank, :]
        reconstructed = np.clip(reconstructed, 0, 1)

        rmse = float(np.sqrt(np.mean((original - reconstructed) ** 2)))
        relative_error = float(
            np.linalg.norm(original - reconstructed, "fro")
            / np.linalg.norm(original, "fro")
        )

        # This counts stored numbers, not the exact file size in bytes.
        stored_numbers = rank * (original.shape[0] + original.shape[1] + 1)
        compression_ratio = total_pixels / stored_numbers
        results.append((rank, rmse, relative_error, compression_ratio))

        ax.imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Rank {rank}\nRMSE {rmse:.4f}")
        ax.axis("off")

    fig.suptitle("SVD compression of a generated fabric pattern")
    fig.tight_layout()
    fig.savefig(output_dir / "svd_reconstructions.png", dpi=150)
    plt.close(fig)

    print("Rank | RMSE   | Relative error | Compression ratio")
    for rank, rmse, relative, ratio in results:
        print(f"{rank:>4} | {rmse:.4f} | {relative:.4f}         | {ratio:.2f}:1")

    ratios = [row[3] for row in results]
    errors = [row[1] for row in results]

    plt.figure(figsize=(7, 5))
    plt.plot(ratios, errors, marker="o")
    for rank, ratio, error in zip(ranks, ratios, errors):
        plt.annotate(f"rank {rank}", (ratio, error), xytext=(5, 6),
                     textcoords="offset points")
    plt.xlabel("Compression ratio")
    plt.ylabel("Reconstruction RMSE")
    plt.title("Compression ratio vs image error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "compression_tradeoff.png", dpi=150)
    plt.close()

    print("For this image, rank 20 looks like a reasonable middle option.")
    print("Rank 5 compresses more but loses more detail. Rank 50 keeps")
    print("more detail, but its storage saving is much smaller.")
    return results

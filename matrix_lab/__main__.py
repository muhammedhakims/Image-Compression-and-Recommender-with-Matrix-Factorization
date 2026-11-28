from pathlib import Path

from matrix_lab.linear_algebra import show_examples
from matrix_lab.image_compression import run_image_demo
from matrix_lab.recommender import run_recommender_demo


def main():
    output_dir = Path("matrix_lab_outputs")
    show_examples()
    run_image_demo(output_dir)
    run_recommender_demo(output_dir)
    print("\nFinished. Check the matrix_lab_outputs folder for the plots.")


if __name__ == "__main__":
    main()

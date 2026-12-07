"""Default command for the predicted-category visual ReAct pipeline."""

import os


def configure():
    os.environ.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
    )


def main():
    configure()
    from eviground.cli.ground import main as run

    run()


if __name__ == "__main__":
    main()

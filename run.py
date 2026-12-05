import argparse

from src.poly_translate.main import main

parser = argparse.ArgumentParser(description="Train and/or evaluate models")
if __name__ == "__main__":
    parser.add_argument("--train", action="store_true", default=False, help="Train models")
    parser.add_argument("--eval", action="store_true", default=False, help="Run evaluation")

    args = parser.parse_args()
    main(args.train, args.eval)
    print("ran")

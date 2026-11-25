import argparse

from src.main import main

parser = argparse.ArgumentParser(description="just something to see if I want only to render the graph or not")
if __name__ == "__main__":
    parser.add_argument("--train", action='store_true', default=False, help="Only train models")

    args = parser.parse_args()
    main(args.train)
    print("ran")

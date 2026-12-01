import argparse
import dino_only_depth
#import spi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()

    dino_only_depth.run(record=args.record)


if __name__ == "__main__":
    main()


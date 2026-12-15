"""Compatibility entry point for the validated Flickr8k training script."""

from train_captioner_advanced import parse_args, train


if __name__ == "__main__":
    train(parse_args())

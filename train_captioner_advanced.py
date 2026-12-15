"""Train and validate the ResNet-18 plus LSTM caption model on Flickr8k."""

import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights

from caption_model import CNNLSTMCaptioner


PAD = "<pad>"
START = "<start>"
END = "<end>"
UNKNOWN = "<unk>"
SPECIAL_WORDS = [PAD, START, END, UNKNOWN]
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def tokenize_english(caption):
    return TOKEN_PATTERN.findall(caption.lower())


def read_flickr8k_captions(captions_path):
    """Read Flickr8k.token.txt or a CSV with image and caption columns."""
    captions_path = Path(captions_path)
    with captions_path.open("r", encoding="utf-8-sig", newline="") as file:
        first_line = file.readline()
        file.seek(0)

        if "\t" in first_line:
            pairs = []
            for line in file:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                image_tag, caption = line.split("\t", 1)
                pairs.append((image_tag.split("#", 1)[0], caption.strip()))
            return pairs

        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("The captions file is empty.")
        headers = {header.strip().lower(): header for header in reader.fieldnames}
        image_header = headers.get("image") or headers.get("filename")
        caption_header = headers.get("caption")
        if not image_header or not caption_header:
            raise ValueError(
                "Use Flickr8k.token.txt or a CSV with image and caption columns."
            )
        return [
            (row[image_header].strip(), row[caption_header].strip())
            for row in reader
            if row.get(image_header) and row.get(caption_header)
        ]


def split_by_image(pairs, validation_fraction, seed):
    """Keep all captions for one image in the same split."""
    image_names = sorted({image_name for image_name, _caption in pairs})
    if len(image_names) < 2:
        raise ValueError("At least two distinct images are needed for training.")

    random.Random(seed).shuffle(image_names)
    validation_count = max(1, round(len(image_names) * validation_fraction))
    validation_count = min(validation_count, len(image_names) - 1)
    validation_names = set(image_names[:validation_count])

    training_pairs = [
        pair for pair in pairs if pair[0] not in validation_names
    ]
    validation_pairs = [
        pair for pair in pairs if pair[0] in validation_names
    ]
    return training_pairs, validation_pairs


def make_vocabulary(captions, minimum_frequency):
    counts = Counter(
        token
        for caption in captions
        for token in tokenize_english(caption)
    )
    vocabulary = {word: index for index, word in enumerate(SPECIAL_WORDS)}
    for word in sorted(counts):
        if counts[word] >= minimum_frequency and word not in vocabulary:
            vocabulary[word] = len(vocabulary)
    return vocabulary


class ImageOnlyDataset(Dataset):
    def __init__(self, image_dir, image_names, transform):
        self.image_dir = Path(image_dir)
        self.image_names = image_names
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_name = self.image_names[index]
        with Image.open(self.image_dir / image_name) as source:
            image = source.convert("RGB")
        return image_name, self.transform(image)


def extract_image_features(model, image_dir, image_names, transform, device, batch_size):
    """Compute each frozen CNN feature once instead of once per caption."""
    dataset = ImageOnlyDataset(image_dir, image_names, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model.encoder.eval()
    features_by_name = {}

    print(f"Extracting CNN features for {len(dataset)} unique images...")
    # Use no_grad rather than inference_mode because these cached features are
    # later inputs to trainable decoder layers.
    with torch.no_grad():
        for batch_number, (names, images) in enumerate(loader, start=1):
            features = model.encoder(images.to(device)).cpu()
            for name, feature in zip(names, features):
                features_by_name[name] = feature
            if batch_number % 50 == 0 or batch_number == len(loader):
                print(f"  Images processed: {min(batch_number * batch_size, len(dataset))}/{len(dataset)}")
    return features_by_name


class CaptionFeatureDataset(Dataset):
    def __init__(self, pairs, vocabulary, features_by_name, max_caption_length):
        self.samples = []
        self.vocabulary = vocabulary
        self.features_by_name = features_by_name
        self.max_caption_length = max_caption_length
        unknown_id = vocabulary[UNKNOWN]

        for image_name, caption in pairs:
            if image_name not in features_by_name:
                continue
            words = tokenize_english(caption)[: max_caption_length - 2]
            token_ids = [vocabulary[START]]
            token_ids.extend(vocabulary.get(word, unknown_id) for word in words)
            token_ids.append(vocabulary[END])
            self.samples.append((image_name, token_ids))

        if not self.samples:
            raise ValueError("No captions could be paired with extracted image features.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_name, token_ids = self.samples[index]
        return (
            self.features_by_name[image_name],
            torch.tensor(token_ids, dtype=torch.long),
        )


def collate_captions(batch):
    image_features, captions = zip(*batch)
    return (
        torch.stack(image_features),
        pad_sequence(captions, batch_first=True, padding_value=0),
    )


def run_epoch(model, loader, loss_function, device, optimizer=None):
    training = optimizer is not None
    if training:
        model.decoder.train()
    else:
        model.decoder.eval()
    model.encoder.eval()

    total_loss = 0.0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch_number, (image_features, captions) in enumerate(loader, start=1):
            image_features = image_features.to(device)
            captions = captions.to(device)
            inputs = captions[:, :-1]
            targets = captions[:, 1:]

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model.decoder(image_features, inputs)
            loss = loss_function(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += float(loss.item())

            if training and batch_number % 200 == 0:
                print(f"  Training batches: {batch_number}/{len(loader)}")

    return total_loss / max(len(loader), 1)


def train(args):
    images_dir = Path(args.images_dir)
    captions_file = Path(args.captions_file)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image folder was not found: {images_dir}")
    if not captions_file.is_file():
        raise FileNotFoundError(f"Caption file was not found: {captions_file}")
    if args.epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    torch.manual_seed(args.seed)
    all_pairs = read_flickr8k_captions(captions_file)
    valid_pairs = [
        (image_name, caption)
        for image_name, caption in all_pairs
        if (images_dir / image_name).is_file()
    ]
    missing_count = len(all_pairs) - len(valid_pairs)
    if not valid_pairs:
        raise ValueError(f"No images matched captions in {images_dir}.")

    training_pairs, validation_pairs = split_by_image(
        valid_pairs,
        args.validation_fraction,
        args.seed,
    )
    vocabulary = make_vocabulary(
        [caption for _name, caption in training_pairs],
        args.minimum_frequency,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training on {device}. "
        f"Train captions: {len(training_pairs)}. "
        f"Validation captions: {len(validation_pairs)}. "
        f"Words: {len(vocabulary)}."
    )
    if missing_count:
        print(f"Skipped {missing_count} captions whose image files were missing.")

    transform = ResNet18_Weights.DEFAULT.transforms()
    image_names = sorted({name for name, _caption in valid_pairs})
    model = CNNLSTMCaptioner(
        vocabulary_size=len(vocabulary),
        embedding_size=args.embedding_size,
        hidden_size=args.hidden_size,
        pretrained=True,
    ).to(device)
    print("The first run may download pretrained ResNet-18 weights.")
    features_by_name = extract_image_features(
        model,
        images_dir,
        image_names,
        transform,
        device,
        args.image_batch_size,
    )

    training_data = CaptionFeatureDataset(
        training_pairs,
        vocabulary,
        features_by_name,
        args.max_caption_length,
    )
    validation_data = CaptionFeatureDataset(
        validation_pairs,
        vocabulary,
        features_by_name,
        args.max_caption_length,
    )
    training_loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_captions,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_captions,
    )

    optimizer = torch.optim.Adam(
        model.decoder.parameters(),
        lr=args.learning_rate,
    )
    loss_function = nn.CrossEntropyLoss(ignore_index=vocabulary[PAD])
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        train_loss = run_epoch(
            model,
            training_loader,
            loss_function,
            device,
            optimizer=optimizer,
        )
        validation_loss = run_epoch(
            model,
            validation_loader,
            loss_function,
            device,
        )
        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"training loss: {train_loss:.4f} - "
            f"validation loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocabulary": vocabulary,
                    "config": {
                        "embedding_size": args.embedding_size,
                        "hidden_size": args.hidden_size,
                        "max_caption_length": args.max_caption_length,
                    },
                    "training_summary": {
                        "best_epoch": best_epoch,
                        "training_loss": train_loss,
                        "validation_loss": validation_loss,
                        "seed": args.seed,
                    },
                },
                output_path,
            )
            print(f"  Saved best model to {output_path.resolve()}")
        else:
            epochs_without_improvement += 1
            print(
                "  Validation loss did not improve "
                f"({epochs_without_improvement}/{args.patience} patience)."
            )

        if epochs_without_improvement >= args.patience:
            print("Stopping early because validation loss stopped improving.")
            break

    print(
        f"Training complete. Best epoch: {best_epoch}; "
        f"best validation loss: {best_validation_loss:.4f}."
    )
    print(f"Best model saved to {output_path.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", default="data/Images")
    parser.add_argument("--captions-file", default="data/Flickr8k.token.txt")
    parser.add_argument("--output", default="models/captioner.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--minimum-frequency", type=int, default=2)
    parser.add_argument("--embedding-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--max-caption-length", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

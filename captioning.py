"""Load the trained CNN-LSTM model and translate its English caption to Arabic."""

from functools import lru_cache
import os
from pathlib import Path

from PIL import Image


if os.environ.get("VERCEL"):
    # Vercel functions allow temporary writes under /tmp.
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "models" / "captioner.pt"


class CaptioningError(RuntimeError):
    """A clear message for a missing model or inference problem."""


@lru_cache(maxsize=1)
def load_captioner():
    try:
        import torch
        from torchvision.models import ResNet18_Weights

        from caption_model import CNNLSTMCaptioner
    except ImportError as error:
        raise CaptioningError(
            "Image-model packages are missing. Install the project requirements first."
        ) from error

    if not CHECKPOINT_PATH.exists():
        raise CaptioningError(
            "The image model has not been trained yet. Follow the Flickr8k training steps in README.md."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=False,
        )
    except Exception as error:
        raise CaptioningError(f"Could not open the trained model: {error}") from error

    vocabulary = checkpoint["vocabulary"]
    config = checkpoint["config"]
    model = CNNLSTMCaptioner(
        vocabulary_size=len(vocabulary),
        embedding_size=config["embedding_size"],
        hidden_size=config["hidden_size"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    word_to_id = vocabulary
    id_to_word = {index: word for word, index in word_to_id.items()}
    transform = ResNet18_Weights.DEFAULT.transforms()
    return torch, model, transform, device, word_to_id, id_to_word, config


@lru_cache(maxsize=1)
def load_translator():
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as error:
        raise CaptioningError(
            "Translation packages are missing. Install the project requirements first."
        ) from error

    model_name = "Helsinki-NLP/opus-mt-en-ar"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    except Exception as error:
        raise CaptioningError(
            "Could not download the English-to-Arabic translation model. "
            "Connect to the internet and try again."
        ) from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return torch, tokenizer, model, device


def generate_english_caption(image_stream):
    torch, model, transform, device, word_to_id, id_to_word, config = load_captioner()

    try:
        image = Image.open(image_stream).convert("RGB")
    except Exception as error:
        raise CaptioningError("The uploaded file could not be read as an image.") from error

    image_tensor = transform(image).unsqueeze(0).to(device)
    start_id = word_to_id.get("<start>")
    end_id = word_to_id.get("<end>")
    unknown_id = word_to_id.get("<unk>")
    if start_id is None or end_id is None or unknown_id is None:
        raise CaptioningError("The saved model vocabulary is incomplete.")

    beam_size = 3
    with torch.inference_mode():
        image_features = model.encoder(image_tensor)
        initial_state = model.decoder.initial_state(image_features)
        beams = [([start_id], 0.0, initial_state, False)]

        for _ in range(config["max_caption_length"]):
            candidates = []
            for token_ids, score, state, finished in beams:
                if finished:
                    candidates.append((token_ids, score, state, True))
                    continue

                current_word = torch.tensor([token_ids[-1]], dtype=torch.long, device=device)
                logits, next_state = model.decoder.step(current_word, state)
                log_probabilities = torch.log_softmax(logits[0], dim=-1)
                next_scores, next_ids = torch.topk(
                    log_probabilities,
                    k=min(beam_size, log_probabilities.shape[0]),
                )

                for next_score, next_id_tensor in zip(next_scores, next_ids):
                    next_id = int(next_id_tensor.item())
                    next_tokens = token_ids + [next_id]
                    candidates.append(
                        (
                            next_tokens,
                            score + float(next_score.item()),
                            (next_state[0].clone(), next_state[1].clone()),
                            next_id == end_id,
                        )
                    )

            def rank(beam):
                generated_length = max(1, len(beam[0]) - 1)
                return beam[1] / (generated_length ** 0.7)

            beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
            if beams and all(beam[3] for beam in beams):
                break

        best_tokens = max(
            beams,
            key=lambda beam: beam[1] / (max(1, len(beam[0]) - 1) ** 0.7),
        )[0]
        words = [
            id_to_word.get(token_id, id_to_word[unknown_id])
            for token_id in best_tokens[1:]
            if token_id not in (end_id, start_id, word_to_id.get("<pad>"))
        ]

    caption = " ".join(words).strip()
    if not caption:
        raise CaptioningError(
            "The model did not produce a caption. Try training it for more epochs."
        )
    return caption


def translate_to_arabic(english_caption):
    torch, tokenizer, model, device = load_translator()
    try:
        inputs = tokenizer(
            english_caption,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.inference_mode():
            translated_ids = model.generate(
                **inputs,
                max_new_tokens=80,
                num_beams=4,
            )
        return tokenizer.decode(translated_ids[0], skip_special_tokens=True).strip()
    except Exception as error:
        raise CaptioningError(f"Arabic translation failed: {error}") from error


def generate_arabic_caption(image_stream):
    english_caption = generate_english_caption(image_stream)
    arabic_caption = translate_to_arabic(english_caption)
    if not arabic_caption:
        raise CaptioningError("The translation model returned an empty caption.")
    return {"english": english_caption, "arabic": arabic_caption}

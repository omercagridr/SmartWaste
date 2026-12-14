"""Image preprocessing, identical to the validation transform in the notebook.

Training notebook, Section 3 (val_tf and WasteDataset.__getitem__):
    ImageOps.exif_transpose -> convert('RGB') -> Resize((224, 224))
    -> ToTensor -> Normalize(ImageNet mean, std)
Size, mean and std come from config.json, not from constants in this file.
No augmentation here: augmentation was only used for training images.

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import io

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes cannot be read as an image."""


def build_transform(config):
    size = config["image_size"]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(config["mean"], config["std"]),
    ])


def open_image(source):
    """Open a path or raw bytes as an RGB PIL image, as the notebook did.

    exif_transpose matters for phone photos: they are often stored sideways
    with a rotation flag in the EXIF data.
    """
    if isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise InvalidImageError("The uploaded file is empty.")
        source = io.BytesIO(source)
    try:
        with Image.open(source) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("The file could not be read as an image.") from exc

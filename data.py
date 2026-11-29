from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import random_split

IMAGE_SIZE = 224


def make_transforms(image_size: int = IMAGE_SIZE):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def load_imagefolder(root: str, image_size: int = IMAGE_SIZE, val_fraction: float = 0.2, seed: int = 42):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    train_tf, eval_tf = make_transforms(image_size)
    base = datasets.ImageFolder(root, transform=None)
    if len(base.classes) < 2:
        raise ValueError("At least two class folders are required.")
    if len(base) < 10:
        raise ValueError("At least 10 images are required for a train/validation split.")
    # Create two views over identical samples so validation has no random augmentation.
    train_ds = datasets.ImageFolder(root, transform=train_tf)
    val_ds = datasets.ImageFolder(root, transform=eval_tf)
    n_val = max(1, int(round(len(base) * val_fraction)))
    n_train = len(base) - n_val
    if n_train < 1:
        raise ValueError("Dataset is too small for the requested split.")
    generator = __import__('torch').Generator().manual_seed(seed)
    train_subset, val_subset = random_split(range(len(base)), [n_train, n_val], generator=generator)
    from torch.utils.data import Subset
    return Subset(train_ds, train_subset.indices), Subset(val_ds, val_subset.indices), base.classes

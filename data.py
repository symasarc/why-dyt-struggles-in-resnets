"""Dataset loading for CIFAR-10/100, SVHN and Tiny-ImageNet.

Used by train.py through ``get_data``. CIFAR and SVHN can be served from GPU memory
(``GPULoader``), which removes the CPU augmentation bottleneck on machines with few
cores; Tiny-ImageNet always uses the standard torchvision CPU pipeline.
"""
import shutil
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data"
TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "tinyimagenet": ((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
}
CLASSES = {"cifar10": 10, "cifar100": 100, "svhn": 10, "tinyimagenet": 200}


def prepare_tiny(root):
    """Download and extract Tiny-ImageNet, converting val/ to ImageFolder layout."""
    base = Path(root) / "tiny-imagenet-200"
    if not base.exists():
        archive = Path(root) / "tiny-imagenet-200.zip"
        if not archive.exists():
            urllib.request.urlretrieve(TINY_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
    val = base / "val"
    if (val / "images").exists():
        for line in (val / "val_annotations.txt").read_text().splitlines():
            filename, wnid = line.split("\t")[:2]
            (val / wnid).mkdir(exist_ok=True)
            shutil.move(str(val / "images" / filename), str(val / wnid / filename))
        shutil.rmtree(val / "images")
    return base


def build(name, root, train, transform):
    """Return the torchvision dataset for ``name``."""
    root = str(root)
    if name == "cifar10":
        return torchvision.datasets.CIFAR10(root, train, transform, download=True)
    if name == "cifar100":
        return torchvision.datasets.CIFAR100(root, train, transform, download=True)
    if name == "svhn":
        return torchvision.datasets.SVHN(root, "train" if train else "test", transform,
                                         download=True)
    if name == "tinyimagenet":
        base = prepare_tiny(root)
        return torchvision.datasets.ImageFolder(str(base / ("train" if train else "val")),
                                                transform)
    raise ValueError(name)


class GPULoader:
    """Serve uint8 images stored on the GPU, with random crop and flip when training.

    Augmentation matches the CPU pipeline: zero padding before normalization, so the
    padded border equals a black pixel after normalization. All randomness comes from
    ``generator`` (a CPU generator) so that its state can be checkpointed and restored.
    """

    def __init__(self, images, labels, batch_size, mean, std, train, pad=0, flip=False,
                 generator=None, device="cuda"):
        self.images, self.labels = images, labels
        self.batch_size, self.train, self.pad, self.flip = batch_size, train, pad, flip
        self.generator, self.device = generator, device
        self.mean = torch.tensor(mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, -1, 1, 1)

    def __len__(self):
        return -(-len(self.images) // self.batch_size)

    def normalize(self, batch):
        return (batch.float() / 255 - self.mean) / self.std

    def augment(self, batch):
        """Random crop (zero padding) and optional horizontal flip, then normalize."""
        n, _, h, w = batch.shape
        pad = self.pad
        batch = F.pad(batch.float() / 255, (pad, pad, pad, pad))
        top, left = torch.randint(0, 2 * pad + 1, (2, n), generator=self.generator).to(self.device)
        rows = (top[:, None] + torch.arange(h, device=self.device))[:, :, None]
        cols = (left[:, None] + torch.arange(w, device=self.device))[:, None, :]
        batch = batch[torch.arange(n, device=self.device)[:, None, None], :, rows, cols]
        # Advanced indexing yields a channels-last layout; BN is much slower on it.
        batch = batch.permute(0, 3, 1, 2).contiguous()
        if self.flip:
            mask = (torch.rand(n, generator=self.generator) < 0.5).to(self.device)
            batch = torch.where(mask.view(n, 1, 1, 1), batch.flip(3), batch)
        return (batch - self.mean) / self.std

    def __iter__(self):
        count = len(self.images)
        if self.train:
            order = torch.randperm(count, generator=self.generator).to(self.device)
        else:
            order = torch.arange(count, device=self.device)
        for start in range(0, count, self.batch_size):
            idx = order[start:start + self.batch_size]
            batch = self.images[idx]
            yield (self.augment(batch) if self.train else self.normalize(batch)), self.labels[idx]


def raw_tensors(dataset, name):
    """Return (N, C, H, W) uint8 images and labels from a torchvision dataset."""
    if name == "svhn":
        return torch.as_tensor(dataset.data), torch.as_tensor(dataset.labels)
    images = torch.as_tensor(dataset.data).permute(0, 3, 1, 2).contiguous()
    return images, torch.as_tensor(dataset.targets)


def dataset_labels(dataset):
    labels = getattr(dataset, "targets", None)
    return torch.as_tensor(dataset.labels if labels is None else labels)


def val_split(labels, val_size, val_seed=0):
    """Return (train_idx, val_idx), a class-stratified split of the training set.

    Depends only on ``labels``, ``val_size`` and ``val_seed``, never on the training seed.
    """
    classes = int(labels.max()) + 1
    if val_size % classes:
        raise ValueError(f"--val_size must be divisible by the number of classes ({classes})")
    generator = torch.Generator().manual_seed(val_seed)
    per_class = val_size // classes
    val = []
    for c in range(classes):
        idx = (labels == c).nonzero().flatten()
        val.append(idx[torch.randperm(len(idx), generator=generator)[:per_class]])
    val = torch.cat(val).sort().values
    mask = torch.ones(len(labels), dtype=torch.bool)
    mask[val] = False
    return mask.nonzero().flatten(), val


def get_data_gpu(name, root, batch_size, subset, seed, device="cuda", val_size=0, val_seed=0):
    mean, std = STATS[name]
    train_set, test_set = build(name, root, True, None), build(name, root, False, None)
    x_train, y_train = raw_tensors(train_set, name)
    x_test, y_test = raw_tensors(test_set, name)
    perm = torch.randperm(len(x_train), generator=torch.Generator().manual_seed(0))
    selected = perm[:subset] if subset else torch.arange(len(x_train))
    if val_size:
        selected, val_idx = val_split(y_train, val_size, val_seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = GPULoader(x_train[selected].to(device), y_train[selected].to(device),
                             batch_size, mean, std, True, 4, name != "svhn", generator, device)
    test_loader = GPULoader(x_test.to(device), y_test.to(device), 256, mean, std, False,
                            device=device)
    diag_batch = train_loader.normalize(x_train[perm[:256]].to(device))
    if val_size:
        val_loader = GPULoader(x_train[val_idx].to(device), y_train[val_idx].to(device), 256,
                               mean, std, False, device=device)
        return train_loader, test_loader, CLASSES[name], diag_batch, val_loader
    return train_loader, test_loader, CLASSES[name], diag_batch


def get_data(name, root=DEFAULT_ROOT, batch_size=128, subset=0, workers=2, seed=0, gpu=False,
             val_size=0, val_seed=0):
    """Return (train_loader, test_loader, num_classes, diagnostic_batch).

    With ``val_size`` > 0 a fifth element, the validation loader, is appended; those images
    are held out of training and use the test transform.

    The diagnostic batch is 256 fixed, un-augmented training images. ``subset`` keeps
    that many randomly chosen (fixed seed) training examples for quick smoke tests.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if val_size and subset:
        raise ValueError("--val_size cannot be combined with --subset")
    if gpu:
        return get_data_gpu(name, root, batch_size, subset, seed, val_size=val_size,
                            val_seed=val_seed)
    mean, std = STATS[name]
    size, pad = (64, 8) if name == "tinyimagenet" else (32, 4)
    augment = [T.RandomCrop(size, padding=pad)]
    if name != "svhn":
        augment.append(T.RandomHorizontalFlip())
    normalize = [T.ToTensor(), T.Normalize(mean, std)]
    train_tf, test_tf = T.Compose(augment + normalize), T.Compose(normalize)

    train_set = build(name, root, True, train_tf)
    test_set = build(name, root, False, test_tf)
    diag_set = build(name, root, True, test_tf)
    perm = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(0))
    if val_size:
        train_idx, val_idx = val_split(dataset_labels(train_set), val_size, val_seed)
        train_set = torch.utils.data.Subset(train_set, train_idx.tolist())
        val_set = torch.utils.data.Subset(diag_set, val_idx.tolist())
    if subset:
        train_set = torch.utils.data.Subset(train_set, perm[:subset].tolist())
    diag_batch = torch.stack([diag_set[i][0] for i in perm[:256].tolist()])

    generator = torch.Generator().manual_seed(seed)
    loader_kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size, shuffle=True,
                                               generator=generator, **loader_kw)
    test_loader = torch.utils.data.DataLoader(test_set, 256, **loader_kw)
    if val_size:
        val_loader = torch.utils.data.DataLoader(val_set, 256, **loader_kw)
        return train_loader, test_loader, CLASSES[name], diag_batch, val_loader
    return train_loader, test_loader, CLASSES[name], diag_batch

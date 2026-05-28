from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, random_split
import data_explore
from tqdm import tqdm
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

@dataclass
class TrainConfig:
    """Configurations (saved or newly created) for training.
    """

    from_scratch: bool = True
    start_epoch: int = 0

    best_loss: float = float("inf")
    best_acc: float = 0.0
    best_train_loss: float = float("inf")
    best_train_acc: float = 0.0

    criterion_instance: nn.Module = field(default_factory=nn.CrossEntropyLoss)
    optimizer: optim.Optimizer = None
    scheduler: optim.lr_scheduler.LRScheduler = None

    num_epoch_this_time: int = 5
    total_num_epoch: int = 0

    validate: bool = True
    validation_dataloader: DataLoader = None
    validate_freq: int = 2
    train_log: bool = True
    train_log_freq: int = 2
    
    train_val_split_seed: int = 0


def flatten_image(img: torch.Tensor) -> torch.Tensor:
    assert img.ndim == 3
    return torch.flatten(img, start_dim=0)


class TransformedSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, target = self.subset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, target

class ImageDatasetPrep:
    def __init__(self, trainset, testset, seed, flatten=False, num_workers=0, batch_size=32):
        self.origin_trainset = trainset
        self.seed = seed
        self.flatten = flatten
        self.num_workers = num_workers
        self.batch_size = batch_size
        
        generator = torch.Generator().manual_seed(self.seed)
        train_split = int(len(self.origin_trainset) * 0.9)
        val_split = len(self.origin_trainset) - train_split
        train, val = random_split(self.origin_trainset, [train_split, val_split], generator=generator)
        train_mean, train_std = data_explore.compute_mean_std_dataset(train)
        self.stats = {"std": train_mean, "mean": train_std}
        
        transforms = self.build_img_transforms()
        self.train = TransformedSubset(train, transform=transforms["train"])
        self.val = TransformedSubset(val, transform=transforms["test"])
        self.test = TransformedSubset(testset, transform=transforms['test'])
        
    def build_img_transforms(self):
        
        train_transforms = [
            transforms.Resize(224),
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(p=0.5), 
            # transforms.RandomRotation(degrees=(-5, 5)),
            # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.01),
            # transforms.RandomAffine(
            #     degrees=0,
            #     translate=(0, 0),  # (0.05, 0.05),
            #     scale=(0.9, 1.1),
            #     shear=2,
            # ),
            # transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            # transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(
                # mean=self.stats['mean'],
                # std=self.stats['std'],
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),   
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ]
        
        test_transforms = [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(
                # mean=self.stats['mean'],
                # std=self.stats['std'],
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),   
        ]
        
        if self.flatten:
            train_transforms.append(flatten_image)
            test_transforms.append(flatten_image)

        return {
            "train": transforms.Compose(train_transforms),
            "test": transforms.Compose(test_transforms),
        }

    def load_train_validation_data(self) -> tuple[DataLoader, DataLoader]:
        
        return DataLoader(
            self.train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        ), DataLoader(
            self.val,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )


    def load_test_data(self) -> DataLoader:

        return DataLoader(
            self.test,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        
    def get_trainset_stats(self) -> dict[str, torch.Tensor]:
        return self.stats

def evaluate(model, dataloader, criterion_instance=None, show_confidence_dist=False):
    if not criterion_instance: criterion_instance = nn.CrossEntropyLoss()
    loss = 0.0
    num_samples = 0
    correct_predictions = 0
    confidences = []
    correct_mask = []
    softmax = nn.Softmax(dim=1)
    model.eval()
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            num_samples += inputs.size(0)
            predictions = model(inputs)
            if show_confidence_dist:
                predictions = softmax(predictions)
            loss += criterion_instance(predictions, targets) * inputs.size(0)
            batch_confidences, predicted_targets = torch.max(predictions, dim=1)
            correct_predictions += (predicted_targets == targets).sum().item()
            if show_confidence_dist:
                confidences += batch_confidences.tolist()
                correct_mask += (predicted_targets == targets).tolist()
    acc = correct_predictions / num_samples
    loss = loss / num_samples

    model.train()
    
    if show_confidence_dist:
        tensor_confidences = torch.tensor(confidences)
        tensor_correct_mask = torch.tensor(correct_mask)
        data_explore.show_val_dist(tensor_confidences[tensor_correct_mask], title="Confidence Distribution - Correct Predictions")
        data_explore.show_val_dist(tensor_confidences[~tensor_correct_mask], title="Confidence Distribution - Wrong Predictions")

    return acc, loss


def log_train_metrics(model, dataloader, cfg: TrainConfig, epoch_num: int):
    acc, loss = evaluate(model, dataloader, cfg.criterion_instance)

    if cfg.best_train_acc < acc:
        cfg.best_train_acc = acc
    if cfg.best_train_loss > loss:
        cfg.best_train_loss = loss

    print(
        f"Training result for epoch {epoch_num}: "
        f"Acc {acc * 100}%, Loss {loss}, "
        f"Best Acc {cfg.best_train_acc * 100}%, Best Loss {cfg.best_train_loss}"
    )
    
def validate(model, cfg: TrainConfig, epoch_num):
    
    if not cfg.validation_dataloader:
        print("validation_dataloader must be provided to validate.")
   
    acc, eval_loss = evaluate(model, cfg.validation_dataloader, cfg.criterion_instance)
    print(
        f"Validation result for epoch {epoch_num}: "
        f"Acc {acc * 100}%, Loss {eval_loss}, "
        f"Best Acc {max(cfg.best_acc, acc) * 100}%, Best Loss {min(cfg.best_loss, eval_loss)}"
    )
    if cfg.best_acc < acc: cfg.best_acc = acc
    if cfg.best_loss > eval_loss: cfg.best_loss = eval_loss
    

def train(
    model, 
    dataloader, 
    cfg: TrainConfig, 
    dataset_name='dataset1',
    model_name="model1", 
    checkpoint_prefix='train',
    save=True
):
    
    model.train()
    num_epoch_this_time_so_far = 0
    try:
        pbar = tqdm(range(cfg.num_epoch_this_time))
        for epoch_i in pbar:
            epoch_num = epoch_i + 1
            pbar.set_description(f"Epoch {epoch_num} training...")

            for inputs, targets in dataloader:
                cfg.optimizer.zero_grad()
                outputs = model(inputs)
                loss = cfg.criterion_instance(outputs, targets)
                loss.backward()
                cfg.optimizer.step()

            if cfg.train_log and epoch_i % cfg.train_log_freq == 0:
                log_train_metrics(model, dataloader, cfg, epoch_num)
            if cfg.validate and epoch_i % cfg.validate_freq == 0:
                validate(model, cfg, epoch_num)
                    
            if cfg.scheduler: cfg.scheduler.step()
            num_epoch_this_time_so_far += 1

    except KeyboardInterrupt:
        if not save: return
        cfg.num_epoch_this_time = num_epoch_this_time_so_far
        checkpointer(model, cfg, dataset_name, model_name, checkpoint_prefix)
        return
    
    if not save: return
    checkpointer(model, cfg, dataset_name, model_name, checkpoint_prefix)


def checkpointer(model, cfg: TrainConfig, dataset_name, model_name, prefix, root=Path("./checkpoints")):

    prefix = prefix + '_'
    folder_path = Path(root) / Path(dataset_name) / Path(model_name)
    if not folder_path.exists(): folder_path.mkdir(parents=True, exist_ok=True)
    item_path = Path(prefix + datetime.now().strftime(r"%Y-%m-%d_%H-%M-%S"))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": cfg.optimizer.state_dict(),
            "scheduler_state_dict": cfg.scheduler.state_dict() if cfg.scheduler else None,
            "start_epoch": cfg.total_num_epoch + cfg.num_epoch_this_time + 1,
            "total_num_epoch": cfg.total_num_epoch + cfg.num_epoch_this_time,
            "best_loss": cfg.best_loss if cfg.best_loss else None,
            "best_acc": cfg.best_acc if cfg.best_acc else None,
            "best_train_loss": cfg.best_train_loss if cfg.best_train_loss else None,
            "best_train_acc": cfg.best_train_acc if cfg.best_train_acc else None,
            "criterion": cfg.criterion_instance,
            "validate": cfg.validate,
            "validate_freq": cfg.validate_freq,
            "train_log": cfg.train_log,
            "train_freq": cfg.train_log_freq,
            "train_test_split_seed": cfg.train_val_split_seed,
        },
        folder_path / item_path,
    )


def load_checkpoint(path, model, optim_class=None, scheduler_class=None, scheduler_configs=None):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint.get("model_state_dict"))
    if optim_class:
        optimizer = optim_class(model.parameters())
        optimizer.load_state_dict(checkpoint.get("optimizer_state_dict"))
    else: optimizer = None
    if scheduler_class and not scheduler_configs:
        raise RuntimeError("scheduler_configs, even if arbitrary, need to be provided to load scheduler state dict.")
    elif scheduler_class:    
        scheduler = scheduler_class(optimizer, *scheduler_configs[0], **scheduler_configs[1])
        scheduler.load_state_dict(checkpoint.get("scheduler_state_dict"))
    else: scheduler = None
    return model, TrainConfig(
        optimizer=optimizer,
        scheduler=scheduler,
        from_scratch=False,
        total_num_epoch=checkpoint.get("total_num_epoch", 0),
        start_epoch=checkpoint.get("start_epoch", 0),
        best_loss=checkpoint.get("best_loss", float("inf")),
        best_acc=checkpoint.get("best_acc", 0.0),
        best_train_loss=checkpoint.get("best_train_loss", float("inf")),
        best_train_acc=checkpoint.get("best_train_acc", 0.0),
        criterion_instance=checkpoint.get("criterion", nn.CrossEntropyLoss()),
        validate=checkpoint.get("validate", False),
        validation_dataloader=None,
        validate_freq=checkpoint.get("validate_freq", 2),
        train_log=checkpoint.get("train_log", True),
        train_log_freq=checkpoint.get("train_freq", 2),
        train_val_split_seed=checkpoint.get("train_test_split_seed", 0),
    )




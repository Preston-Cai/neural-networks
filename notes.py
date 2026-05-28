import torch
import numpy as np
import torch.nn as nn

#######################
# torch tensors       #
#######################

a = torch.tensor([3, 4], dtype=torch.float32)
b = torch.tensor([2, 3])
print(a * b - 5)

t_pos = torch.sqrt(torch.norm(a)) + 1e-6

print(torch.log(t_pos))

bool_b = torch.tensor([[False, True], [True, False]])
bool_a = torch.tensor([[True, False], [True, True]])

print("\ntorch.logical_and(bool_a, bool_b):\n", torch.logical_and(bool_a, bool_b))

np_arr = np.array([[3, 2], [2, 1]])
print(torch.tensor(np_arr), '\n', torch.from_numpy(np_arr))

print(torch.stack((a, b))[1, 1]) # 3.

# masking
mask = a > 3
c = torch.tensor([[[3, 4]], [[4, 3]]])
print(mask)
print(a[mask])

mask2 = c > 3
print(mask2)
print(c[mask2])

print(a[torch.tensor([1, 1, 0, 1])])

# reshape and permute
print(torch.arange(10, 20).reshape(2, 5)[:, torch.tensor([0, 2, 4])])
x = torch.tensor([2, 3, 4, 5])
y = x.view(2, 2)
print(x.storage().data_ptr() == y.storage().data_ptr())
print(x.is_contiguous())

img = torch.randn(size=(3, 12, 12))   # channel, height, width
img = img.permute(1, 2, 0)
print(img.shape)
print(torch.rand((3, 4, 5)))

larger_img = torch.cat((img, img), dim=1)

# stacking and concatenating (important)
e = torch.arange(6).view(2, 3)
f = torch.arange(6, 12).view(2, 3)
ef = torch.stack((e, f), dim=1)
print(e)
print(f)
print(ef)
ef2 = torch.cat((e, f), dim=1)
print(e)
print(f)
print(ef2)

# broadcasting (check from rightmost dim to leftmost)
v1 = torch.arange(6).reshape(2, 3)
v2 = torch.tensor([[1], [1]])
print((v1 + v2).shape)
v3 = torch.tensor([1, 1])
# print(v1 + v3)  # runtime error: first align rightmost dim 2 with dim 3, failed
v4 = torch.tensor(19)
print((v1 + v4).shape)   # (2, 3)

# convertion
v3.to(torch.float16)
v1.float()  # to(float32)

print(v1.device)
device = torch.device('cuda')
try:
    v1 = torch.tensor([2], device=device)
except:
    print('no cuda')

# autograd
x = torch.tensor([3., 4.])
w = torch.tensor(10.0, requires_grad=True)
b = torch.tensor([1., -1.])
b.requires_grad_(True)

y = w * x + b
assert y.requires_grad
loss = torch.norm(y)

# loss.backward()
# print(w.grad, b.grad)

grad_tensor = torch.ones_like(y)
y.backward(gradient=grad_tensor, retain_graph=True)
print(w.grad)   # 7 = <x, [1, 1]> = 3 + 4 = 7

# note: when del y/del x and x is a vector, it gives a vector [del y/del x1, del y/del x2]
# when y is a vector, and the the given gradient is a vector v, then the result is <v, del y/del x>

with torch.no_grad():
    z = w * x + b
    print(z.requires_grad)
    
y_no_grad = y.detach() # compare to .requires_no_grad_(False), this is not in-place (a new isolated tensor)

# gradient accumulation: learn more here https://apxml.com/courses/getting-started-with-pytorch/chapter-3-automatic-differentiation-autograd/gradient-accumulation


#######################
#  custom module, layers, acitvation, loss
#######################

class MyNN(nn.Module):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.activation = nn.ReLU()
        
        # self.layer1 = nn.Linear(in_features=10, out_features=5)
        # or define explicitly
        self.layer1_weights = nn.Parameter(torch.randn(5, 10))
        
    def forward(self, x):
        # x = self.layer1(x)
        # return self.activation(x)
        
        return torch.matmul(x, self.layer1_weights)
    
module = MyNN()
print(module)

for name, param in module.named_parameters():
    print(f"param name: {name}, param shape: {param.shape}, requires grad: {param.requires_grad}")
    
    
"""
parameters(): Returns an iterator over all nn.Parameter objects within the module (including those in submodules). This is typically used to provide the model's parameters to an optimizer.
named_parameters(): Similar to parameters(), but yields tuples of (parameter name, parameter object). Useful for inspecting or selectively modifying specific parameters.
children(): Returns an iterator over the immediate child modules (submodules defined as attributes).
modules(): Returns an iterator over all modules within the network, starting with the module itself and then recursively iterating through all submodules.
state_dict(): Returns a Python dictionary containing the entire state of the module, primarily mapping each parameter and buffer name to its corresponding tensor. This is fundamental for saving model weights.
load_state_dict(): Loads a state (usually from a saved file) back into the module, restoring parameters and buffers.
to(device): Moves all the module's parameters and buffers to the specified device (e.g., 'cuda' for GPU or 'cpu'). This is important for hardware acceleration.
train(): Sets the module and its submodules to training mode. This affects layers like Dropout and BatchNorm, which behave differently during training and evaluation.
eval(): Sets the module and its submodules to evaluation mode.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F # Often used for functional APIs like activation functions

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.activation = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, output_size)
        print(f"Initialized SimpleMLP: Input={input_size}, Hidden={hidden_size}, Output={output_size}")
        print(f"Layer 1: {self.layer1}")
        print(f"Activation: {self.activation}")
        print(f"Layer 2: {self.layer2}")
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

# --- Usage Example ---
# Define dimensions
in_size = 784 # Example: Flattened 28x28 image
hidden_units = 128
out_size = 10   # Example: 10 classes for classification

# Instantiate the MLP
mlp_model = SimpleMLP(input_size=in_size, hidden_size=hidden_units, output_size=out_size)

# Create dummy input (batch_size=32)
dummy_mlp_input = torch.randn(32, in_size)
print(f"\nDummy MLP input shape: {dummy_mlp_input.shape}")

# Forward pass
mlp_output = mlp_model(dummy_mlp_input)
print(f"MLP output shape: {mlp_output.shape}")

# Inspect parameters
print("\nMLP Model Parameters:")
for name, param in mlp_model.named_parameters():
    if param.requires_grad:
        print(f"  Name: {name}, Shape: {param.shape}")
        
        
# CNN layer
# out_channels: number of filters to apply
conv_layer = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5)
image_batch = torch.randn(16, 3, 512, 512)    # batch, c, h, w

output_feature_maps = conv_layer(image_batch)
print(image_batch.shape, output_feature_maps.shape)
print(conv_layer.bias.shape)
print(conv_layer.weight.shape)


# RNN
rnn_layer = nn.RNN(input_size=5, hidden_size=30, batch_first=True)

# if not batch_first, then input will be (sequence length, batch, input feature)

input_seq_batch = torch.randn(10, 20, 5)  # batch, sequence length, input feature

# defualt to zero if not set
initial_hidden_state = torch.randn(1, 10, 30)  # number of layers, batch, hidden size

output_sequence, final_hidden_state = rnn_layer(input_seq_batch, initial_hidden_state)
print(output_sequence.shape)
print(final_hidden_state.shape)

# Activation functions
nn.ReLU()
nn.Sigmoid()
nn.Tanh()
nn.PReLU()

input_size, hidden_size, output_size = 784, 128, 10
# nn.Sequential container
model_v1 = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

from collections import OrderedDict
model_v2 = nn.Sequential(OrderedDict([
    ('fc1', nn.Linear(input_size, hidden_size)), # Fully connected layer 1
    ('relu1', nn.ReLU()),                      # ReLU activation
    ('fc2', nn.Linear(hidden_size, output_size)) # Fully connected layer 2
]))

print(model_v2.fc1.weight.shape)
print(model_v2[0].bias.shape)


# loss functions

# Regression Loss
loss_fn1 = nn.MSELoss()
loss_fn2 = nn.L1Loss()   # mean absolute error

predictions = torch.randn(3, 5)  # batch, oupput feature
targets = torch.randn(3, 5)
print(loss_fn1(predictions, targets).item())   # output is a scalar

# classification loss
loss_fn3 = nn.CrossEntropyLoss()  # automatically apply LogSoftmax and then NLLLoss

# raw scores: logits
prediction_logits = torch.randn(3, 5, requires_grad=True)    # a batch of 3
target_class = torch.tensor([3, 2, 4])   # three samples


# binary classification
loss_fn_bce_logits = nn.BCEWithLogitsLoss()   # nn.Sigmoid followed by nn.BCELoss

# Example: Batch of 4 samples, 1 output node (binary classification)
predictions_logits_bin = torch.randn(4, 1, requires_grad=True) # Raw logits
# Targets should be floats (0.0 or 1.0)
targets_bin = torch.tensor([[1.0], [0.0], [0.0], [1.0]])
loss_bce = loss_fn_bce_logits(predictions_logits_bin, targets_bin)
print(f"BCE With Logits Loss: {loss_bce.item()}")


##########################################
# Optimizer, training, and data handling #
##########################################

import torch.optim as optim

optimSGD = optim.SGD(params=model_v2.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

optimAdam = optim.Adam(params=model_v2.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-5)

# typicall workflow

model_v2.train()

# batch size = 16; 5 batches in total

# training illustration
data_loader = [(torch.randn(16, 784), torch.randint(1, 8, dtype=torch.long, size=(16,))) for _ in range(5)]
for inputs, targets in data_loader:
    
    optimSGD.zero_grad()
    predictions = model_v2(inputs)
    loss = loss_fn3(predictions, targets)
    loss.backward()
    optimSGD.step()
        
##### Custom dataset #####

# dataset abstract class
from torch.utils.data import Dataset

# subclassing Dataset for the DataLoader to use
class CustomDataset(Dataset):

    def __init__(self, features, labels):
        super().__init__()
        
        assert len(features) == len(labels)
        self.features = features
        self.labels = labels
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, index):
        
        feature = self.features[index]
        label = self.labels[index]
        
        # return a sample
        return (
            (torch.tensor(feature, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long))  # assume classification label
        )
        
from PIL import Image
import pandas as pd
import os

class ImageFileListDataset(Dataset):
    
    def __init__(self, csv_file, root_dir, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
                            Assumes columns: 'image_path', 'label'
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                                        on a sample.
        """
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform # We'll discuss transforms later
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, index):
        
        img_rel_path = self.annotations.iloc[index, 0]    # assume first col is img name
        img_full_path = os.path.join(self.root_dir, img_rel_path)
        
        try: 
            img = Image.open(img_full_path).convert("RGB")
        except FileNotFoundError:
            print("Error opening image at index", index)
            return None, None
        
        label = self.annotations.iloc[index, 1]
        label = torch.tensor(int(label), dtype=torch.long)
        
        if self.transform:
            img = self.transform(img)
            
        # manually convert
        if not isinstance(img, torch.Tensor):
            # from H, W, C to C, H, W, and normalize to [0, 1]
            img = torch.tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1) / 255.0  
            
        return img, label
        

###### built-in dataset ######

import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([transforms.ToTensor()])

train_dataset = torchvision.datasets.CIFAR10(
    root='./data',    # equivalently: ./data/, data/, or data
    train=True,
    download=False,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=False,
    transform=transform
)
img, label = train_dataset[0]
print(img.shape)
print(label)

# other datasets builtin: torchaudio, torchtext

# common data processing
size = 512
transforms.Resize(size)
transforms.CenterCrop(size)
transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# common data augmentation (random modification of train set to create more training samples)
# used only for train set
transforms.RandomHorizontalFlip(p=0.5)
transforms.RandomRotation(degrees=(30, 50))   # (min, max) or just a single number
transforms.ColorJitter(brightness=0.2, contrast=0.0, saturation=0.1, hue=0.2)  
# brightness=0.2 means randomly picking a brightness factor between [max(0, 1 - 0.2), 1 + 0.2]

# Example transform pipeline for training
train_transform = transforms.Compose([
    transforms.Resize(256),             # Resize smaller edge to 256
    transforms.RandomCrop(224),         # Randomly crop a 224x224 patch
    transforms.RandomHorizontalFlip(),  # Randomly flip horizontally
    transforms.ToTensor(),              # Convert PIL Image to tensor (0-1 range)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], # Normalize with ImageNet stats
                         std=[0.229, 0.224, 0.225])
])
# Example transform pipeline for validation/testing (no augmentation)
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),         # Center crop to 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# integrate transforms with existing dataset (using ImageFolder)
# from torchvision.datasets import ImageFolder

# train_dataset = ImageFolder(
#     root='./data/img/train',  # for illustration only
#     transform=train_transform,
# )


##### Dataloader #####
from torch.utils.data import Dataset, DataLoader
features = torch.randn(500, 12)
labels = torch.randint(1, 8, (500,))    # 500 samples, 8 classes
dataset = CustomDataset(features=features, labels=labels)

# drop_last: drop last batch since it might be smaller; num_workers: parallelizing loader
train_loader = DataLoader(
    dataset=dataset, 
    batch_size=32, 
    shuffle=True, 
    drop_last=True,
    num_workers=4,
)

# This need to go inside the main block to work properly: 
# otherwise, the code for worker spawning is rerun and create new workers (infinite recursion)
# for i, batch in enumerate(train_loader):
#     features, labels = batch
#     print(features.shape)
#     print(labels.shape)
#     # here proceed with training steps
    
    
# samplers
from torch.utils.data import (
    SequentialSampler,      # default if shuffle=False in the dataloader
    RandomSampler,          # default if shuffle=True
    SubsetRandomSampler, 
    WeightedRandomSampler,      # used for imbalanced dataset
)

num_samples = 500
class_counts = torch.bincount(labels)   # return a Tensor, where index == class_label
sample_weights = torch.tensor([labels[t] for t in labels])
sampler = WeightedRandomSampler(sample_weights, num_samples, replacement=True)
dataloader2 = DataLoader(dataset, sampler=sampler, batch_size=32)


# once the sampler provides the indices, the data loader fetches individual samples from 
# the dataset. Then collate function put them into batches of seperated features and labels
# custom collate funciton: handle variable-length sequences into batch
from torch.nn.utils.rnn import pad_sequence

def pad_collate(batch):
    # batch: list of tuples (sequence, label), where the sequence has varying length
    seqs = [item[0] for item in batch]
    labs = [item[1] for item in batch]
    
    seqs_padded = pad_sequence(seqs, batch_first=True, padding_value=0)
    return seqs_padded, torch.tensor(labs)


##########################################
# Evaluation and Model Checkpoints       #
##########################################
def evaluate(model, data_loader, criterion, device):

    model.eval()

    with torch.no_grad():
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        for inputs, targets in data_loader:
            
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            predictions = model(inputs)
            
            print("Shape predictions:", predictions.shape)
            print("Shape targets:", targets.shape)
            
            # dim=0, meaning batch size; mul by batch size because loss_fn usually compute average per batch
            total_loss += criterion(predictions, targets) * inputs.size(0)  
            
            # torch.max returns a tuple of (tensor_vals, tensor_inds)
            _, predicted_targets = torch.max(predictions, dim=1)   # take the index of max final activation per batch
            
            correct_predictions += (predicted_targets == targets).sum().item()

            total_samples += inputs.size(0)
            
        print("Averge loss:", total_loss / total_samples)
        print(f"Accuracy: {correct_predictions / total_samples * 100}%")
        
    model.train()
    
def save(model, path, epoch=0, loss=None, optimizer=None):
    checkpoint = {
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    torch.save(checkpoint, path)
    
def load(path, train=True, *args, **kwargs):
    checkpoint = torch.load(path)
    
    if train:
        model = nn.Sequential(*args, **kwargs)
        optim = torch.optim.Adam(model.parameters(), lr=0.01)
        model.load_state_dict(checkpoint['model_state_dict'])
        optim.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint['loss']
        model.train()
    else:
        model = nn.Sequential(*args, **kwargs)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    
    
    
if __name__ == '__main__':
    evaluate(model_v2, data_loader, nn.CrossEntropyLoss(), device=torch.tensor(1).device)
    save(model_v2, './classfier_1_train')
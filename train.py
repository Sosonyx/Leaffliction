#!/usr/bin/env python3
import argparse
import os
import random
import shutil
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from augmentation import AUGMENTATIONS, augmentation

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')
VALIDATION_PART = 0.2
BATCH_SIZE = 32

# Every image becomes a 128x128 tensor with values between 0 and 1
TO_TENSOR = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


# 'image (1).JPG' -> True, 'image (1)_flip.JPG' -> False
def is_original(file):
    name = os.path.splitext(file)[0]
    return name.split('_')[-1] not in AUGMENTATIONS


# Step 1: copy 80% of each class in <output>/train
#   and 20% in <output>/validation
# Only the original images are used: an augmented copy of a validation image
#   in the training set would be cheating
def split_images(root, output):
    for folder, _, files in os.walk(root):
        images = []
        for file in sorted(files):
            if file.lower().endswith(IMAGE_EXTENSIONS) and is_original(file):
                images.append(file)
        if not images:
            continue

        random.shuffle(images)
        nb_validation = round(len(images) * VALIDATION_PART)
        parts = {'validation': images[:nb_validation],
                 'train': images[nb_validation:]}

        class_name = os.path.basename(os.path.normpath(folder))
        for part, part_images in parts.items():
            destination = os.path.join(output, part, class_name)
            os.makedirs(destination, exist_ok=True)
            for image in part_images:
                shutil.copy(os.path.join(folder, image), destination)


# One block: detect patterns, then divide the image size by 2
def block(nb_inputs, nb_filters):
    return nn.Sequential(
        nn.Conv2d(nb_inputs, nb_filters, kernel_size=3, padding=1),
        nn.BatchNorm2d(nb_filters),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def build_model(nb_classes):
    return nn.Sequential(
        block(3, 32),              # 128x128 -> 64x64
        block(32, 64),             # 64x64 -> 32x32
        block(64, 128),            # 32x32 -> 16x16
        block(128, 256),           # 16x16 -> 8x8
        nn.AdaptiveAvgPool2d(1),   # 8x8 -> 1 number per filter
        nn.Flatten(),
        nn.Dropout(0.3),           # against overfitting
        nn.Linear(256, nb_classes),  # 256 numbers -> 1 score per class
    )


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


# Step 3: the same loop as a linear regression, with batches of images
def train_model(model, dataset, epochs, device):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # The learning rate decreases slowly from 0.001 to 0
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)            # predict
            loss = criterion(scores, labels)  # measure the error
            optimizer.zero_grad()             # forget the previous gradient
            loss.backward()                   # compute the gradient
            optimizer.step()                  # update the parameters

            total_loss += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
        scheduler.step()  # smaller steps at the next epoch
        print(f'Epoch {epoch + 1}/{epochs}: '
              f'loss {total_loss / len(dataset):.4f}, '
              f'train accuracy {correct / len(dataset):.2%}', flush=True)


# Step 4: count the good answers on images the model has never seen
def evaluate(model, dataset, device):
    correct = 0
    model.eval()
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=BATCH_SIZE):
            scores = model(images.to(device))
            correct += (scores.argmax(1).cpu() == labels).sum().item()
    print(f'Accuracy: {correct}/{len(dataset)} '
          f'= {correct / len(dataset):.2%}')


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Learn to recognize leaf diseases.')
    parser.add_argument('directory', help='folder with one subfolder by class')
    parser.add_argument('-o', '--output', default='learnings',
                        help='where to save the learnings')
    parser.add_argument('-e', '--epochs', type=int, default=10,
                        help='number of passes over the images')
    return parser.parse_args()


def main():
    args = parse_arguments()
    if not os.path.isdir(args.directory):
        sys.exit(f'Error: {args.directory} is not a directory')
    # Never overwrite learnings: the zip must match signature.txt
    if os.path.exists(args.output) or os.path.exists(args.output + '.zip'):
        sys.exit(f'Error: {args.output} already exists, '
                 'remove it or choose another name with -o')

    random.seed(42)
    torch.manual_seed(42)

    train_folder = os.path.join(args.output, 'train')
    validation_folder = os.path.join(args.output, 'validation')
    split_images(args.directory, args.output)
    if not os.path.isdir(train_folder):
        sys.exit(f'Error: no image found in {args.directory}')
    augmentation(train_folder)  # Step 2: balance the training set only

    train_set = ImageFolder(train_folder, TO_TENSOR)
    validation_set = ImageFolder(validation_folder, TO_TENSOR,
                                 allow_empty=True)

    device = get_device()
    print(f'\nTraining on {len(train_set)} images ({device})')
    model = build_model(len(train_set.classes)).to(device)
    train_model(model, train_set, args.epochs, device)

    if len(validation_set) > 0:
        print(f'\nValidation on {len(validation_set)} images never seen')
        evaluate(model, validation_set, device)

    torch.save({'classes': train_set.classes,
                'model': model.cpu().state_dict()},
               os.path.join(args.output, 'model.pth'))
    parent, name = os.path.split(os.path.abspath(args.output))
    shutil.make_archive(args.output, 'zip', parent, name)
    print(f'\nLearnings saved in {args.output}.zip')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
import argparse
import os
import shutil
import sys

import cv2 as cv
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

from train import TO_TENSOR, build_model, evaluate
from transformation import perform_mask


# Rebuild the model with the parameters saved by train.py
def load_model(learnings):
    if not os.path.isdir(learnings) and os.path.isfile(learnings + '.zip'):
        shutil.unpack_archive(learnings + '.zip',
                              os.path.dirname(os.path.abspath(learnings)))
    path = os.path.join(learnings, 'model.pth')
    if not os.path.isfile(path):
        sys.exit(f'Error: {path} not found, run train.py first')

    saved = torch.load(path)
    model = build_model(len(saved['classes']))
    model.load_state_dict(saved['model'])
    model.eval()
    return model, saved['classes']


# Return the most probable class and its probability
def predict(model, classes, path):
    image = TO_TENSOR(Image.open(path).convert('RGB'))
    with torch.no_grad():
        scores = model(image.unsqueeze(0))  # a batch of 1 image
    probabilities = scores.softmax(1)[0]
    best = probabilities.argmax().item()
    return classes[best], probabilities[best].item()


def show_prediction(path, class_name, probability):
    image = cv.imread(path)
    images = {'Original': image, 'Transformed': perform_mask(image)}

    figure, axes = plt.subplots(1, 2, figsize=(10, 6))
    for axis, (title, img) in zip(axes, images.items()):
        axis.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        axis.set_title(title)
        axis.axis('off')
    figure.suptitle(f'Class predicted: {class_name} ({probability:.1%})',
                    y=0.08, fontsize=16)
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Recognize the disease of a leaf.')
    parser.add_argument('path', help='an image, or a folder of classes '
                                     'to measure the accuracy')
    parser.add_argument('-l', '--learnings', default='learnings',
                        help='learnings saved by train.py')
    args = parser.parse_args()
    model, classes = load_model(args.learnings)

    if os.path.isdir(args.path):
        try:
            folder = ImageFolder(args.path, TO_TENSOR)
        except FileNotFoundError:
            sys.exit(f'Error: {args.path} has an empty class or no class')
        if folder.classes != classes:
            sys.exit(f'Error: {args.path} must contain the folders: '
                     + ', '.join(classes))
        evaluate(model, folder, 'cpu')
        return

    try:
        class_name, probability = predict(model, classes, args.path)
    except OSError:
        sys.exit(f'Error: {args.path} is not an image')
    print(f'Class predicted: {class_name} ({probability:.1%})')
    show_prediction(args.path, class_name, probability)


if __name__ == '__main__':
    main()

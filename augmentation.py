#!/usr/bin/env python3

import argparse
import os
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from pathlib import Path


AUGMENTATIONS = {
 'rotation': transforms.RandomRotation(30),

 'crop': transforms.RandomResizedCrop(256, scale=(0.5, 1.0),
                                      ratio=(0.75, 1.33)),

 'blur': transforms.GaussianBlur(kernel_size=(5, 9), sigma=(1.0, 5)),

 'distortion': transforms.RandomPerspective(distortion_scale=0.5,
                                            p=1.2),

 'color': transforms.ColorJitter(brightness=0.6, contrast=0.6,
                                 saturation=0.6, hue=0.5),

 'flip': transforms.RandomHorizontalFlip(p=1.0),
}


def single_augmentation(image, path_without_extension):
    created_files = []
    for augmentation in AUGMENTATIONS.values():
        augmented = transforms.Compose([augmentation])(image)
        filename = (path_without_extension + "_"
                    + list(AUGMENTATIONS.keys())
                    [list(AUGMENTATIONS.values()).index(augmentation)]
                    + ".JPG")

        augmented.save(filename)
        created_files.append(filename)
    return created_files


def augmentation(path):

    if path.endswith(('.jpg', '.JPG')):
        try:
            image = Image.open(path)
        except Exception as e:
            print(f"Error opening image {path}: {e}")
            return []
        path_without_extension = path.rsplit('.', 1)[0]
        created_files = single_augmentation(image, path_without_extension)

        print(f"Augmentation script succesfully executed for {path}.")

        return created_files

    elif Path(path).is_dir():
        folder_counts = {}
        for current_dir, subdirs, files in os.walk(path):
            folder_counts[current_dir] = len(files)
            biggest_folder = max(folder_counts, key=folder_counts.get)

        print(f'''Biggest folder is:
        {biggest_folder} with {folder_counts[biggest_folder]} files.''')

        for file in folder_counts:
            if (folder_counts[file] != folder_counts[biggest_folder]
                    and folder_counts[file] > 0):
                print(f"Augmenting images in {file}...")
                for image_file in Path(file).glob('*.JPG'):
                    image = Image.open(image_file)
                    path_without_extension = str(image_file).rsplit('.', 1)[0]
                    single_augmentation(image, path_without_extension)
                    folder_counts[file] += len(AUGMENTATIONS)
                    if folder_counts[file] >= folder_counts[biggest_folder]:
                        break
        print("\nNew distribution of files in folders:")
        for file, count in folder_counts.items():
            print(f"  {file}: {count}")
    else:
        print(f"Invalid path: {path}! Provide an image file or directory.")

        return []


def main(path=None):

    args = argparse.ArgumentParser(description="Augmentation for images.")
    args.add_argument("-p", "--path", type=str,
                      help="Path to the image or folder.")
    args = args.parse_args()

    if args.path is None:
        print("Missing path. Please provide the path to the image or folder.")
        return

    created_files = augmentation(args.path)

    if not created_files:
        return

    fig, axs = plt.subplots(2, 3, figsize=(15, 5))

    x, y = 0, 0
    for file in created_files:
        axs[y, x].imshow(Image.open(file))
        axs[y, x].set_title(file.split('_')[-1].split('.')[0])
        axs[y, x].axis('off')
        x += 1
        if x == 3:
            x = 0
            y += 1
    plt.show()


if __name__ == "__main__":
    main()

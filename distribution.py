#!/usr/bin/env python3
import os
import sys

import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')

COLORS =    ['#257de0', '#f47230', '#00b894', '#f2a600',
            '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']

# For each folder we check if it contains images and count them
# "counts" is a dictionary where the key is the folder name
#   and the value is the number of images in that folder
def count_images(root):
    counts = {}
    for folder, _, files in os.walk(root): 
        images = []
        for file in files:
            if file.lower().endswith(IMAGE_EXTENSIONS):
                images.append(file)
        if images:
            folder_name = os.path.basename(folder) # For example, "Apple_scab"
            counts[folder_name] = counts.get(folder_name, 0) + len(images)
    return counts

# We extract the plant name from the folder name and group the counts by plant
# plants is a dictionary where the key is the plant name (apple or grape) 
#   and the value is another dictionary
def group_by_plant(counts):
    plants = {}
    for folder_name in sorted(counts):
        plant = folder_name.split('_')[0].capitalize()
        if plant not in plants:
            plants[plant] = {}
        plants[plant][folder_name] = counts[folder_name]
    return plants


def show_distribution(plants):
    _, axes = plt.subplots(len(plants), 2, squeeze=False,
                             figsize=(14, 5 * len(plants)))

    for row, (plant, counts) in enumerate(plants.items()):
        names = list(counts.keys())
        values = list(counts.values())
        colors = COLORS[:len(names)]
        left, right = axes[row]

        left.pie(values, labels=names, colors=colors, autopct='%1.1f%%')
        left.set_title(f'{plant} class distribution')

        right.bar(names, values, color=colors)
        right.set_title(f'{plant} number of images')
        right.tick_params(axis='x', rotation=20)

    plt.tight_layout()
    plt.show()


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: ./Distribution.py <directory>')
    root = sys.argv[1]
    if not os.path.isdir(root):
        sys.exit(f'Error: {root} is not a directory')

    counts = count_images(root)
    if not counts:
        sys.exit(f'Error: no image found in {root}')

    plants = group_by_plant(counts)
    for plant, plant_counts in plants.items():
        print(f'{plant}:')
        for folder_name, number in plant_counts.items():
            print(f'  {folder_name:<20} {number}')
    show_distribution(plants)


if __name__ == '__main__':
    main()
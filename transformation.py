import cv2 as cv
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path


def perform_blur(img):

    img_copy = img.copy()

    gray_img = cv.cvtColor(img_copy, cv.COLOR_BGR2GRAY)
    blurred_img = cv.GaussianBlur(gray_img, (5, 5), 1)
    treshold_img = cv.threshold(
        blurred_img, 127, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)[1]
    return treshold_img


def perform_mask(img):
    img_copy = img.copy()
    HVS_img = cv.cvtColor(img_copy, cv.COLOR_BGR2HSV)

    Green_LB = np.array([15, 20, 20])
    Green_UB = np.array([100, 255, 255])
    masked_img = cv.inRange(HVS_img, Green_LB, Green_UB, cv.THRESH_BINARY)

    result = np.full_like(img_copy, 255)
    result[masked_img == 255] = img_copy[masked_img == 255]
    return result


def perform_roi(img):
    img_copy = img.copy()
    HVS_img = cv.cvtColor(img_copy, cv.COLOR_BGR2HSV)

    Green_LB = np.array([15, 20, 20])
    Green_UB = np.array([100, 255, 255])
    masked_img = cv.inRange(HVS_img, Green_LB, Green_UB, cv.THRESH_BINARY)

    countours, _ = cv.findContours(
        masked_img, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    roi_img = cv.drawContours(img_copy, countours, -1, (0, 255, 0), 5)
    return roi_img


def perform_analyze(img):
    img_copy = img.copy()
    HVS_img = cv.cvtColor(img_copy, cv.COLOR_BGR2HSV)

    Green_LB = np.array([15, 20, 20])
    Green_UB = np.array([100, 255, 255])
    masked_img = cv.inRange(HVS_img, Green_LB, Green_UB, cv.THRESH_BINARY)

    countours, _ = cv.findContours(
        masked_img, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    try:
        leaf_countour = max(countours, key=cv.contourArea)
    except ValueError:
        print("No contours found in the image.")
        return img_copy

    filtered_countours = []

    for countour in countours:
        M = cv.moments(countour)
        if M['m00'] == 0:
            continue

        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        if cv.pointPolygonTest(leaf_countour, (cx, cy), False) >= 0:
            filtered_countours.append(countour)

    full_countours_img = cv.drawContours(
        img_copy, filtered_countours, -1, (0, 0, 255), 2)
    leaf_countour_img = cv.drawContours(
        full_countours_img, [leaf_countour], -1, (255, 0, 255), 3)

    M = cv.moments(leaf_countour)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        cv.circle(leaf_countour_img, (cx, cy), 15, (255, 0, 255), 8)

    theta = 0.5 * np.arctan2(
        2 * M['mu11'],
        M['mu20'] - M['mu02']
    )
    ux = np.cos(theta)
    uy = np.sin(theta)

    vx = -uy
    vy = ux

    points = leaf_countour.reshape(-1, 2).astype(float)
    points -= np.array([cx, cy])

    major_projection = points[:, 0] * ux + points[:, 1] * uy
    minor_projection = points[:, 0] * vx + points[:, 1] * vy

    major_start = (
        int(cx + major_projection.min() * ux),
        int(cy + major_projection.min() * uy)
    )

    major_end = (
        int(cx + major_projection.max() * ux),
        int(cy + major_projection.max() * uy)
    )

    minor_start = (
        int(cx + minor_projection.min() * vx),
        int(cy + minor_projection.min() * vy)
    )

    minor_end = (
        int(cx + minor_projection.max() * vx),
        int(cy + minor_projection.max() * vy)
    )

    cv.line(leaf_countour_img, major_start, major_end, (255, 0, 255), 8)
    cv.line(leaf_countour_img, minor_start, minor_end, (255, 0, 255), 8)

    return leaf_countour_img


def perform_landmarks(img):
    img_copy = img.copy()
    HVS_img = cv.cvtColor(img_copy, cv.COLOR_BGR2HSV)

    Green_LB = np.array([15, 20, 20])
    Green_UB = np.array([100, 255, 255])
    masked_img = cv.inRange(HVS_img, Green_LB, Green_UB, cv.THRESH_BINARY)

    countours = cv.Canny(masked_img, 100, 200)

    max_points = 50

    ys, xs = np.where(countours > 0)
    points = list(zip(xs, ys))

    nb_points = len(points)
    if nb_points == 0:
        return img_copy
    step = max(1, nb_points // max_points)

    for point in points[::step]:
        cv.circle(img_copy, point, 5, (255, 0, 100), -1)

    return img_copy


Transformations = {
    'blur': lambda img: perform_blur(img),
    'mask': lambda img: perform_mask(img),
    'roi': lambda img: perform_roi(img),
    'analyze': lambda img: perform_analyze(img),
    'pseudolandmarks': lambda img: perform_landmarks(img)

}


def single_transformation(image, destination):
    created_files = []
    for transformation in Transformations.values():
        transformed = transformation(image)
        filename = (destination + "_"
                    + list(Transformations.keys())
                    [list(Transformations.values()).index(transformation)]
                    + ".JPG")

        cv.imwrite(filename, transformed)
        created_files.append(filename)
    return created_files


def get_destination_path(path, destination):

    path_without_extension = path.rsplit('.', 1)[0]
    filename = path_without_extension.rsplit('/', 1)[-1]

    destination_path = destination + '/' + filename
    return destination_path


def transformation(path, destination):

    if path.endswith(('.jpg', '.JPG')):
        try:
            image = cv.imread(path)

        except Exception as e:
            print(f"Error opening image {path}: {e}")
            return []

        destination_path = get_destination_path(path, destination)
        created_files = single_transformation(image, destination_path)

        print(f"Transformation script succesfully executed for {path}.")

        return created_files

    elif Path(path).is_dir():
        folder_counts = {}
        for current_dir, subdirs, files in os.walk(path):
            folder_counts[current_dir] = len(files)

        for file in folder_counts:
            if (folder_counts[file] > 0):
                print(f"Transforming images in {file}...")
                for image_file in Path(file).glob('*.JPG'):
                    image = cv.imread(image_file)
                    destination_path = get_destination_path(
                        str(image_file), destination)
                    single_transformation(image, destination_path)
    else:
        print(f"Invalid path: {path}! Provide an image file or directory.")

        return []


def main(path=None):

    args = argparse.ArgumentParser(description="Transformation for images.")
    args.add_argument("-src", "--source", type=str,
                      help="Path to the image or folder.")
    args.add_argument("-dst", "--destination", type=str,
                      help="Destination for the transformed images")
    args = args.parse_args()

    if args.source is None:
        print("Missing path. Please provide the path to the image or folder.")
        return

    if args.destination is None or not Path(args.destination).is_dir():
        print("Missing or invalid destination. "
              "Please provide the destination for the created images.")
        return

    created_files = transformation(args.source, args.destination)

    if not created_files:
        return

    fig, axs = plt.subplots(2, 3, figsize=(15, 5))

    x, y = 0, 0
    for file in created_files:
        axs[y, x].imshow(cv.imread(file), cmap='gray')
        axs[y, x].set_title(file.split('_')[-1].split('.')[0])
        axs[y, x].axis('off')
        x += 1
        if x == 3:
            x = 0
            y += 1
    plt.show()


if __name__ == "__main__":
    main()

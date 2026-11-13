import os
import random
import argparse
import numpy as np
from PIL import Image

def preprocess_image(image_path, output_path):
    # Open the image
    with Image.open(image_path) as img:
        # Pad to square - Creates a black square and pastes the plankton image so it is in the center of the black square
        max_size = max(img.size)
        padded_img = Image.new('RGB', (max_size, max_size), (255, 255, 255)) # kaggle backgrounds are white, so white padding
        padded_img.paste(img, (int((max_size - img.size[0]) / 2), int((max_size - img.size[1]) / 2)))

        # Resize
        resized_img = padded_img.resize((439, 439))

        # Crop
        left = random.randint(0, 439 - 384)
        top = random.randint(0, 439 - 384)
        cropped_img = resized_img.crop((left, top, left + 384, top + 384))

        # Save the processed image
        cropped_img.save(output_path)

def process_directory(input_dir, output_dir):
    print(input_dir)
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            print(file)
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')):
                input_path = os.path.join(root, file)
                relative_path = os.path.relpath(input_path, input_dir)
                output_path = os.path.join(output_dir, relative_path)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                preprocess_image(input_path, output_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess a dataset directory into the 384x384 training format."
    )
    parser.add_argument("input_dir", help="Source dataset directory")
    parser.add_argument("output_dir", help="Destination directory for preprocessed images")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for deterministic crop selection",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    process_directory(args.input_dir, args.output_dir)

# Example usage
# process_directory(os.path.join('./datasets', 'kaggle83'), os.path.join('datasets-preprocessed', 'kaggle83-preprocessed'))
# process_directory(os.path.join('./datasets', 'kaggle38'), os.path.join('datasets-preprocessed', 'kaggle38-preprocessed'))
# process_directory(os.path.join('./datasets', 'zooscan20-cropped'), os.path.join('datasets-preprocessed', 'zooscan20-preprocessed'))
# process_directory(os.path.join('./datasets', 'zooscan93'), os.path.join('datasets-preprocessed', 'zooscan93-preprocessed'))
# process_directory(os.path.join('./datasets', 'whoi22'), os.path.join('datasets-preprocessed', 'whoi22-preprocessed'))
# process_directory(os.path.join('./datasets', 'whoi79'), os.path.join('datasets-preprocessed', 'whoi79-preprocessed'))
# process_directory(os.path.join('./datasets', 'uw38'), os.path.join('datasets-preprocessed', 'uw38-preprocessed'))
# process_directory(os.path.join('./datasets', 'zoolake35'), os.path.join('datasets-preprocessed', 'zoolake35-preprocessed'))
# process_directory(os.path.join('./datasets', 'pmid23'), os.path.join('datasets-preprocessed', 'pmid23-preprocessed'))
# process_directory(os.path.join('./datasets', 'hboi19'), os.path.join('datasets-preprocessed', 'hboi19-preprocessed'))
# process_directory(os.path.join('./datasets', 'uvp66'), os.path.join('datasets-preprocessed', 'uvp66-preprocessed'))
# process_directory(os.path.join('./datasets', 'syke51'), os.path.join('datasets-preprocessed', 'syke51-preprocessed'))


if __name__ == "__main__":
    main()


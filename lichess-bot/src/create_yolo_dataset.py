import os
import sys
import cv2
import numpy as np
import random
import shutil
from pathlib import Path
import argparse

def apply_augmentation(image):
    """Apply data augmentation to an image"""
    augmented_images = []
    
    # Original image
    augmented_images.append(image)
    
    # Brightness variations
    for factor in [0.7, 1.3]:
        bright_img = cv2.convertScaleAbs(image, alpha=factor, beta=0)
        augmented_images.append(bright_img)
    
    # Rotation (slight angles)
    for angle in [5, -5, 10, -10]:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented_images.append(rotated)
    
    # Add noise
    noise_img = image.copy()
    noise = np.random.normal(0, 10, image.shape).astype(np.uint8)
    noise_img = cv2.add(noise_img, noise)
    augmented_images.append(noise_img)
    
    # Blur
    blur_img = cv2.GaussianBlur(image, (3, 3), 0)
    augmented_images.append(blur_img)
    
    return augmented_images

def piece_to_class(piece_name):
    """Map piece name to class index"""
    piece_classes = {
        "black_bishop": 0,
        "black_king": 1,
        "black_knight": 2,
        "black_pawn": 3,
        "black_queen": 4,
        "black_rook": 5,
        "white_bishop": 6,
        "white_king": 7,
        "white_knight": 8,
        "white_pawn": 9,
        "white_queen": 10,
        "white_rook": 11
    }
    
    # Special handling for empty squares - we exclude them from training
    if "empty" in piece_name:
        return None
    
    return piece_classes.get(piece_name)

def create_yolo_dataset(reference_dir, output_dir, augment=True):
    """
    Create a YOLO dataset from reference images
    
    Args:
        reference_dir: Directory containing reference piece images
        output_dir: Directory to save YOLO dataset
        augment: Whether to apply data augmentation
    """
    # Setup directories
    dataset_dir = Path(output_dir)
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    
    # Create train, val, test splits
    for split in ["train", "val"]:
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (labels_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Create data.yaml file
    data_yaml_content = """
# Chess Pieces Dataset
path: {dataset_path}
train: images/train
val: images/val

# Classes
names:
  0: black_bishop
  1: black_king
  2: black_knight
  3: black_pawn
  4: black_queen
  5: black_rook
  6: white_bishop
  7: white_king
  8: white_knight
  9: white_pawn
  10: white_queen
  11: white_rook
    """.format(dataset_path=dataset_dir.absolute())
    
    with open(dataset_dir / "data.yaml", "w") as f:
        f.write(data_yaml_content)
    
    # All images will be saved here first, then split
    all_images = []
    all_labels = []
    
    # Process reference images
    reference_path = Path(reference_dir)
    for piece_dir in reference_path.iterdir():
        if not piece_dir.is_dir():
            # Skip files directly in the reference folder
            continue
        
        piece_name = piece_dir.name
        class_id = piece_to_class(piece_name)
        
        if class_id is None:
            # Skip empty squares
            print(f"Skipping empty square type: {piece_name}")
            continue
        
        for img_path in piece_dir.glob("*.png"):
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    print(f"Could not read image: {img_path}")
                    continue
                
                h, w = img.shape[:2]
                
                # Original image and augmented versions
                images_to_save = [img] if not augment else apply_augmentation(img)
                
                for i, aug_img in enumerate(images_to_save):
                    # Generate unique image name
                    img_name = f"{piece_name}_{img_path.stem}_{i}.png"
                    label_name = f"{piece_name}_{img_path.stem}_{i}.txt"
                    
                    # YOLO format label (class_id, x_center, y_center, width, height)
                    # Since we're using the entire image as a single object, center is 0.5, 0.5
                    # and width and height are 1.0 (full image)
                    label_content = f"{class_id} 0.5 0.5 1.0 1.0"
                    
                    all_images.append((aug_img, img_name))
                    all_labels.append((label_content, label_name))
            
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
    
    # Shuffle and split data (80% train, 20% val)
    combined = list(zip(all_images, all_labels))
    random.shuffle(combined)
    all_images, all_labels = zip(*combined)
    
    split_idx = int(len(all_images) * 0.8)
    train_images = all_images[:split_idx]
    train_labels = all_labels[:split_idx]
    val_images = all_images[split_idx:]
    val_labels = all_labels[split_idx:]
    
    # Save train images and labels
    for (img, img_name), (label, label_name) in zip(train_images, train_labels):
        cv2.imwrite(str(images_dir / "train" / img_name), img)
        with open(labels_dir / "train" / label_name, "w") as f:
            f.write(label)
    
    # Save val images and labels
    for (img, img_name), (label, label_name) in zip(val_images, val_labels):
        cv2.imwrite(str(images_dir / "val" / img_name), img)
        with open(labels_dir / "val" / label_name, "w") as f:
            f.write(label)
    
    print(f"Created YOLO dataset with {len(train_images)} training and {len(val_images)} validation images")
    return dataset_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create YOLO dataset from reference piece images')
    parser.add_argument('--reference_dir', type=str, default='reference_pieces',
                       help='Directory containing reference piece images')
    parser.add_argument('--output_dir', type=str, default='dataset',
                       help='Directory to save YOLO dataset')
    parser.add_argument('--no-augment', dest='augment', action='store_false',
                       help='Disable data augmentation')
    
    args = parser.parse_args()
    
    create_yolo_dataset(args.reference_dir, args.output_dir, args.augment) 
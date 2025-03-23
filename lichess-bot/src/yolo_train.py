import os
import sys
from ultralytics import YOLO
from create_yolo_dataset import create_yolo_dataset

def train_yolo_model(reference_dir, output_dir="dataset", epochs=50, img_size=640, batch_size=16, augment=True):
    """
    Train a YOLO model on chess piece images
    
    Args:
        reference_dir: Directory containing reference piece images
        output_dir: Directory to save the dataset
        epochs: Number of training epochs
        img_size: Image size for training
        batch_size: Batch size for training
        augment: Whether to apply data augmentation
    """
    # Create dataset from reference images
    dataset_dir = create_yolo_dataset(reference_dir, output_dir, augment)
    data_yaml = os.path.join(dataset_dir, 'data.yaml')
    
    if not os.path.exists(data_yaml):
        print(f"Error: data.yaml not found at {data_yaml}")
        return None
    
    # Create models directory
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Initialize YOLO model
    model = YOLO('yolov8n.pt')  # Use the nano model for faster training
    
    # Train the model
    print(f"Training model with {epochs} epochs, image size {img_size}, batch size {batch_size}...")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=10,  # Early stopping
        project=models_dir,
        name='chess_pieces'
    )
    
    # Get path to best model
    best_model_path = os.path.join(models_dir, 'chess_pieces', 'weights', 'best.pt')
    
    if os.path.exists(best_model_path):
        print(f"Training completed. Best model saved to {best_model_path}")
        return best_model_path
    else:
        print(f"Warning: Best model not found at {best_model_path}")
        return None

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLO model on chess pieces')
    parser.add_argument('--reference_dir', type=str, 
                        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "reference_pieces"),
                        help='Directory containing reference piece images')
    parser.add_argument('--output_dir', type=str, default='dataset',
                        help='Directory to save the dataset')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--img_size', type=int, default=640, help='Image size for training')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--no-augment', dest='augment', action='store_false',
                        help='Disable data augmentation')
    
    args = parser.parse_args()
    
    train_yolo_model(args.reference_dir, args.output_dir, args.epochs, args.img_size, args.batch_size, args.augment) 
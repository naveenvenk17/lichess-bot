import os
import cv2
import numpy as np
from ultralytics import YOLO
from src.yolo_board_to_fen import extract_squares, detect_pieces_with_yolo, visualize_detection

def visualize_board(image_path, model_path=None, confidence=0.3, save_path=None, display=True):
    """
    Visualize chess piece detection on a board image with piece names instead of symbols
    
    Args:
        image_path: Path to the chess board image
        model_path: Path to the YOLO model (default: best.pt in models folder)
        confidence: Detection confidence threshold
        save_path: Path to save the visualization (default: results folder)
        display: Whether to display the visualization window
        
    Returns:
        Path to the saved visualization image
    """
    # Set default model path if not provided
    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                 "models", "chess_pieces", "weights", "best.pt")
    
    # Load board image
    board_img = cv2.imread(image_path)
    if board_img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Load YOLO model
    try:
        model = YOLO(model_path)
    except Exception as e:
        raise ValueError(f"Failed to load YOLO model: {e}")
    
    # Extract squares
    board_img, squares, square_coords, square_size = extract_squares(board_img)
    
    # Detect pieces
    board = detect_pieces_with_yolo(model, squares, square_coords, confidence)
    
    # Create visualization with piece names instead of symbols
    vis_img = visualize_detection(board_img, board, square_size)
    
    # Save visualization if requested
    if save_path is None:
        output_dir = "results"
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f"{os.path.basename(image_path)}_detection.png")
    
    cv2.imwrite(save_path, vis_img)
    print(f"Visualization saved to {save_path}")
    
    # Display if requested
    if display:
        cv2.imshow("Chess Piece Detection", vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return save_path

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize chess piece detection')
    parser.add_argument('image_path', type=str, help='Path to chess board image')
    parser.add_argument('--model', type=str, help='Path to trained YOLO model')
    parser.add_argument('--confidence', type=float, default=0.3, help='Detection confidence threshold')
    parser.add_argument('--no-display', action='store_true', help='Do not display visualization window')
    parser.add_argument('--output', type=str, help='Path to save visualization')
    
    args = parser.parse_args()
    
    try:
        visualize_board(args.image_path, args.model, args.confidence, 
                        args.output, not args.no_display)
    
    except Exception as e:
        print(f"Error: {e}")
        import sys
        sys.exit(1) 
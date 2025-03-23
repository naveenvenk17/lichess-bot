import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from src.yolo_board_to_fen import extract_squares, detect_pieces_with_yolo, board_to_fen, visualize_detection

def visualize_yolo_detection(board_image_path, model_path, confidence=0.3):
    """
    Visualize chess piece detection using YOLO model with side-by-side comparison
    """
    # Load board image
    board_img = cv2.imread(board_image_path)
    if board_img is None:
        print(f"Failed to load image: {board_image_path}")
        return False
    
    # Load YOLO model
    try:
        model = YOLO(model_path)
        print(f"Loaded YOLO model from {model_path}")
    except Exception as e:
        print(f"Failed to load YOLO model: {e}")
        return False
    
    # Extract squares
    board_img, squares, square_coords, square_size = extract_squares(board_img)
    
    # Create original visualization
    orig_img = board_img.copy()
    
    # Draw grid on original
    for i in range(9):
        # Horizontal lines
        y = i * square_size
        cv2.line(orig_img, (0, y), (8 * square_size, y), (200, 200, 200), 1)
        
        # Vertical lines
        x = i * square_size
        cv2.line(orig_img, (x, 0), (x, 8 * square_size), (200, 200, 200), 1)
    
    # Add coordinate labels
    for i in range(8):
        # Rank numbers (8 to 1)
        cv2.putText(orig_img, str(8-i), (5, i*square_size + square_size//4), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # File letters (a to h)
        cv2.putText(orig_img, chr(97+i), (i*square_size + square_size//2, 8*square_size - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Detect pieces
    board = detect_pieces_with_yolo(model, squares, square_coords, confidence)
    
    # Convert to FEN
    fen = board_to_fen(board)
    
    # Create YOLO detection visualization
    vis_img = visualize_detection(board_img.copy(), board, square_size)
    
    # Create a side-by-side comparison
    height, width = board_img.shape[:2]
    comparison = np.zeros((height, width * 2 + 20, 3), dtype=np.uint8)
    comparison[:, :width] = orig_img
    comparison[:, width+20:] = vis_img
    
    # Draw a separator line
    cv2.line(comparison, (width+10, 0), (width+10, height), (255, 255, 255), 2)
    
    # Add labels
    cv2.putText(comparison, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "YOLO Detection", (width+30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Add FEN at the bottom
    fen_img = np.zeros((60, comparison.shape[1], 3), dtype=np.uint8)
    cv2.putText(fen_img, f"FEN: {fen}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
    
    # Combine images
    final_img = np.vstack((comparison, fen_img))
    
    # Display the result
    cv2.imshow("YOLO Chess Detection", final_img)
    print(f"Detected FEN: {fen}")
    print("Press any key to close the visualization")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save visualization
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(board_image_path)
    output_path = os.path.join(output_dir, f"{os.path.splitext(base_name)[0]}_yolo_detection.png")
    cv2.imwrite(output_path, final_img)
    print(f"Visualization saved to {output_path}")
    
    return True

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize chess piece detection using YOLO')
    parser.add_argument('image_path', type=str, help='Path to chess board image')
    parser.add_argument('--model', type=str, 
                        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "chess_pieces", "weights", "best.pt"),
                        help='Path to trained YOLO model')
    parser.add_argument('--confidence', type=float, default=0.3, help='Detection confidence threshold')
    
    args = parser.parse_args()
    
    visualize_yolo_detection(args.image_path, args.model, args.confidence) 
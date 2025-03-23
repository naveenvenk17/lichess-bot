import os
import cv2
from ultralytics import YOLO
from src.yolo_board_to_fen import extract_squares, detect_pieces_with_yolo, board_to_fen

def get_board_fen(image_path, model_path=None, confidence=0.3, skip_prints=True):
    """
    Process a chess board image and return its FEN representation
    
    Args:
        image_path: Path to the chess board image
        model_path: Path to the YOLO model (default: best.pt in models folder)
        confidence: Detection confidence threshold
        skip_prints: Whether to skip printing piece detection details
        
    Returns:
        The FEN string representation of the board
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
        # Suppress YOLO model outputs by setting verbose to False
        model.verbose = False
    except Exception as e:
        raise ValueError(f"Failed to load YOLO model: {e}")
    
    # Extract squares
    board_img, squares, square_coords, square_size = extract_squares(board_img)
    
    # Detect pieces
    board = detect_pieces_with_yolo(model, squares, square_coords, confidence, skip_prints)
    
    # Convert to FEN
    fen = board_to_fen(board)
    
    return fen 
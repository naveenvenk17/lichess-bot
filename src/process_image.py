import os
from src.board_extractor import extract_chessboard
import cv2
from src.yolo_detector import get_board_fen

def process_chess_image(image_path, model_path=None, confidence=0.3, extract_only=False):
    """
    Process a chess image by extracting the board and generating FEN notation
    
    Args:
        image_path: Path to the chess image
        model_path: Path to the YOLO model (default: best.pt in models folder)
        confidence: Detection confidence threshold
        extract_only: If True, only extract the board without generating FEN
        
    Returns:
        If extract_only is True: Path to the extracted board image
        If extract_only is False: FEN string of the board position
    """
    # Set default model path if not provided
    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                "models", "chess_pieces", "weights", "best.pt")
    
    # Create result directory
    os.makedirs("results", exist_ok=True)
    
    # Extract board from image
    extracted_board_path = os.path.join("results", f"{os.path.basename(image_path)}_extracted.png")
    extract_chessboard(image_path, extracted_board_path)
    
    # Return just the extracted board path if requested
    if extract_only:
        return extracted_board_path
    
    # Get FEN from extracted board
    fen = get_board_fen(extracted_board_path, model_path, confidence)
    
    return fen

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Process chess image to extract board and generate FEN")
    parser.add_argument("image_path", help="Path to input chess image")
    parser.add_argument("--model", help="Path to trained YOLO model")
    parser.add_argument("--confidence", type=float, default=0.3, help="Detection confidence threshold")
    parser.add_argument("--extract-only", action="store_true", help="Only extract the board without generating FEN")
    
    args = parser.parse_args()
    
    try:
        result = process_chess_image(args.image_path, args.model, args.confidence, args.extract_only)
        
        if args.extract_only:
            print(f"Board extracted to: {result}")
        else:
            print(f"FEN: {result}")
            
    except Exception as e:
        print(f"Error: {e}")
        import sys
        sys.exit(1) 
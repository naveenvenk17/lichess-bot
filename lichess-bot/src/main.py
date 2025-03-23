import os
import sys
from src.board_extractor import extract_chessboard
from src.yolo_detector import get_board_fen

def main():
    # Hardcoded configuration values
    image_path = "samples/board-4.png"
    model_path = "models/chess_pieces/weights/best.pt"
    confidence = 0.3
    
    try:
        # First extract just the chess board from the image
        print("Extracting chessboard from image...")
        extracted_board_path = "results/extracted_board.png"
        extract_chessboard(image_path, extracted_board_path)
        
        # Get FEN string from the extracted board
        print("Detecting pieces and generating FEN...")
        fen = get_board_fen(extracted_board_path, model_path, confidence)
        print(fen)
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 
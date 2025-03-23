"""
Example of how to use the chess board FEN detector programmatically
"""
import os
import sys
from src.yolo_detector import get_board_fen
from src.yolo_visualizer import visualize_board
from src.board_extractor import extract_chessboard
from src.process_image import process_chess_image

def example_usage():
    # Path to your board image
    image_path = "samples/board-2.png"
    
    try:
        # Example 1: Just extract the board from an image
        extracted_board_path = "results/example_extracted.png"
        extracted_board = extract_chessboard(image_path, extracted_board_path)
        print(f"Board extracted to: {extracted_board_path}")
        
        # Example 2: Get FEN from the extracted board
        fen = get_board_fen(extracted_board_path)
        print(f"FEN from extracted board: {fen}")
        
        # Example 3: Visualize the detection on the extracted board
        vis_path = visualize_board(
            extracted_board_path,
            confidence=0.35,
            save_path="results/example_visualization.png",
            display=False
        )
        print(f"Visualization saved to: {vis_path}")
        
        # Example 4: All-in-one processing (extract board and get FEN)
        fen_from_original = process_chess_image(image_path, confidence=0.4)
        print(f"FEN from original image (processed): {fen_from_original}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    example_usage() 
"""
Lichess Bot - Uses ADB to play chess on the Lichess app

This bot:
1. Takes a screenshot of the phone screen
2. Extracts the chess board position
3. Gets a move suggestion from OpenAI
4. Makes the move on the device using ADB
"""

import os
import time
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.board_extractor import extract_chessboard
from src.yolo_detector import get_board_fen
import config
import screen_controller
import move_generator

def get_board_position(screenshot_path):
    """
    Extract the chess board from the screenshot and get the FEN position
    
    Args:
        screenshot_path: Path to the screenshot
        
    Returns:
        FEN string representing the board position
    """
    # Extract chessboard from screenshot
    extract_chessboard(screenshot_path, config.EXTRACTED_BOARD_PATH, debug=False)
    
    # Get FEN string
    fen = get_board_fen(config.EXTRACTED_BOARD_PATH, config.MODEL_PATH, config.CONFIDENCE, skip_prints=True)
    print(f"FEN: {fen}")
    
    return fen

def main():
    """
    Main loop of the bot
    """
    print("Starting Lichess Bot...")
    
    # Keep track of last FEN and move to detect repetition
    last_fen = None
    last_move = None
    invalid_moves = set()  # Store invalid moves
    attempts = 0  # Counter for repeated attempts
    
    try:
        while True:
            # Take a screenshot
            screenshot_path = screen_controller.take_screenshot()
            
            # Get the board position
            fen = get_board_position(screenshot_path)
            
            # Check for repeated position - this indicates the move wasn't valid
            if fen == last_fen and last_move is not None:
                invalid_moves.add(last_move)
                print(f"Move {last_move} appears to be invalid (no change in position)")
                attempts += 1
                
                # If we've had multiple invalid attempts, try with a more specific prompt
                if attempts > 1:
                    move = move_generator.get_best_move(fen, invalid_moves=invalid_moves, retry=True)
                else:
                    move = move_generator.get_best_move(fen, invalid_moves=invalid_moves)
            else:
                # Reset counters if the position changed
                attempts = 0
                invalid_moves.clear()
                move = move_generator.get_best_move(fen)
            
            # Make the move if valid
            if move and move != last_move:
                screen_controller.make_move(move)
                last_move = move
                last_fen = fen
            elif move == last_move:
                print(f"Warning: Suggested move {move} is the same as the last move. Skipping.")
                time.sleep(2)  # Wait briefly before trying again
                continue
            else:
                print("Failed to get move recommendation. Retrying...")
                time.sleep(2)
            
            # Wait for opponent's move
            print("Waiting for opponent's move...")
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\nBot stopped by user.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main() 
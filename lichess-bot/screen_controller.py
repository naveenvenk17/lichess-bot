"""
Screen Controller - Executes chess moves on the device screen using ADB
"""

import subprocess
import time
import config
import re

def run_adb_command(command):
    """
    Run an ADB shell command
    
    Args:
        command: Command to run
        
    Returns:
        Command output
    """
    device_part = f"-s {config.DEVICE_ID}" if config.DEVICE_ID else ""
    full_command = f"{config.ADB_PATH} {device_part} {command}"
    
    result = subprocess.run(full_command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ADB Error: {result.stderr}")
    
    return result.stdout

def take_screenshot():
    """
    Take a screenshot of the device
    
    Returns:
        Path to the saved screenshot
    """
    run_adb_command(f"shell screencap -p /sdcard/screen.png")
    run_adb_command(f"pull /sdcard/screen.png {config.SCREENSHOT_PATH}")
    return config.SCREENSHOT_PATH

def make_move(move):
    """
    Make a move on the device screen
    
    Args:
        move: Move in coordinate notation (e.g., "e2e4" or "g1f3")
    """
    print(f"Executing: {move}")
    
    # Ensure move is in coordinate notation (e.g., "e2e4")
    if len(move) != 4 or not all(c.isalpha() or c.isdigit() for c in move):
        print(f"Invalid move format: {move}")
        return
    
    # Parse the move (e.g., "e2e4" -> from e2 to e4)
    from_square = move[:2]  # e.g., "e2"
    to_square = move[2:4]   # e.g., "e4"
    
    # Convert algebraic notation to coordinates
    def square_to_coords(square):
        # Ensure square is a valid chess square
        if not re.match(r'^[a-h][1-8]$', square):
            raise ValueError(f"Invalid chess square: {square}")
            
        # Calculate board dimensions
        board_width = config.BOARD_BOTTOM_RIGHT[0] - config.BOARD_TOP_LEFT[0]
        board_height = config.BOARD_BOTTOM_RIGHT[1] - config.BOARD_TOP_LEFT[1]
        square_size_x = board_width / 8
        square_size_y = board_height / 8
        
        file_idx = ord(square[0]) - ord('a')  # 'a' -> 0, 'b' -> 1, etc.
        rank_idx = 8 - int(square[1])         # '1' -> 7, '2' -> 6, etc. (flipped for screen coords)
        
        # Calculate center of the square
        x = config.BOARD_TOP_LEFT[0] + (file_idx * square_size_x) + (square_size_x / 2)
        y = config.BOARD_TOP_LEFT[1] + (rank_idx * square_size_y) + (square_size_y / 2)
        
        return int(x), int(y)
    
    try:
        from_x, from_y = square_to_coords(from_square)
        to_x, to_y = square_to_coords(to_square)
        
        # Tap on the source square
        run_adb_command(f"shell input tap {from_x} {from_y}")
        time.sleep(config.MOVE_DELAY)
        
        # Tap on the destination square
        run_adb_command(f"shell input tap {to_x} {to_y}")
        time.sleep(config.MOVE_DELAY)
        
        print("Move complete")
    except ValueError as e:
        print(f"Error: {e}")
        return 
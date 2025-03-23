"""
Configuration values for the lichess bot

NOTE: Replace the placeholder values with your actual values
or copy values from config_backup.py (which should not be committed to Git)
"""

# ADB configuration
ADB_PATH = "adb"  # Path to ADB executable (assumes it's in PATH)
DEVICE_ID = None  # Device ID, set to None to use the first connected device

# Screenshot configuration
SCREENSHOT_PATH = "screen.png"
EXTRACTED_BOARD_PATH = "extracted_board.png"

# YOLO model configuration
MODEL_PATH = "models/chess_pieces/weights/best.pt"
CONFIDENCE = 0.3  # Detection confidence threshold

# OpenAI configuration
OPENAI_API_KEY = "your-openai-api-key-here"  # Replace with your actual API key
OPENAI_MODEL = "gpt-4"  # Model to use for chess move suggestions

# Screen control configuration
# These values will need to be adjusted based on your specific device and screen size
BOARD_TOP_LEFT = (100, 400)  # (x, y) coordinates of top-left corner of the chess board on screen
BOARD_BOTTOM_RIGHT = (800, 1100)  # (x, y) coordinates of bottom-right corner of the chess board on screen
MOVE_DELAY = 0.3  # Delay between touch actions in seconds 
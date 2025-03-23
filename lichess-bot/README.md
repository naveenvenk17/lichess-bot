# Lichess Bot with ADB

This bot automates playing chess on the Lichess mobile app by combining computer vision, machine learning, and automation techniques.

## Overview

The bot follows a sophisticated workflow:

• **Device Interaction**: Uses Android Debug Bridge (ADB) to control the mobile device  
• **Computer Vision**: Extracts the chessboard from screenshots and analyzes the position  
• **AI-Powered Moves**: Gets optimal move suggestions from OpenAI's advanced models  
• **Move Execution**: Translates chess coordinates to screen coordinates for precise taps  
• **Validation**: Ensures suggested moves are valid through a feedback loop  

## Requirements

• Python 3.8+  
• Android Debug Bridge (ADB) installed and configured  
• Android device with Lichess app installed  
• OpenAI API key  
• YOLO model for chess piece recognition  
• Well-lit chessboard that is clearly visible on screen  
• Chess board should be aligned (not rotated) for optimal recognition  
• Reference images of each piece type (for training your own model)  

## Code Structure

• `main.py`: Main orchestration script that manages the entire bot workflow  
• `config.py`: Configuration values for ADB, OpenAI, screen coordinates, etc.  
• `move_generator.py`: Handles communication with OpenAI to get move suggestions  
• `screen_controller.py`: Manages device interaction through ADB commands  
• `src/`: Contains the computer vision components:  
  - `board_extractor.py`: Isolates the chessboard from screenshots  
  - `yolo_detector.py`: Identifies chess pieces using the YOLO model  
  - `yolo_board_to_fen.py`: Converts detected pieces to FEN notation  
  - `yolo_train.py`: Training script for the YOLO model  
  - `yolo_visualizer.py`: Visualizes detection results  
  - `process_image.py`: Complete pipeline for board extraction and FEN generation  

## Detailed Process Flow

### 1. Screenshot Capture
• The bot takes a screenshot of the device using ADB commands  
• The screenshot is saved locally for analysis  
• ADB pulls the image from the device to the computer  

### 2. Chessboard Extraction
• The screenshot is processed to isolate just the chessboard  
• Uses computer vision techniques to:  
  - Convert to grayscale and apply adaptive thresholding  
  - Find contours to identify the chessboard shape  
  - Perform perspective transformation to get a clean, square board  
  - Resize to ensure the board is properly aligned for analysis  

### 3. Board Position Analysis
• The extracted chessboard is processed to determine piece positions:  
  - Board is divided into 64 squares  
  - YOLO (You Only Look Once) neural network model analyzes each square  
  - Pieces are identified with high confidence thresholds  
  - Empty squares are properly classified  
  - The board state is converted to FEN (Forsyth-Edwards Notation)  

### 4. Move Generation
• The FEN position is sent to OpenAI's model with specific instructions:  
  - Prompts are designed to get responses in coordinate notation (e.g., "e2e4")  
  - Temperature settings balance consistency with creativity  
  - Invalid moves are tracked to avoid repeating errors  
  - Retry mechanism uses more detailed prompts for challenging positions  
  - Responses are cleaned and validated to ensure proper format  

### 5. Move Execution
• The suggested move is translated to screen coordinates:  
  - Board dimensions are calculated using top-left and bottom-right coordinates  
  - Algebraic notation is converted to precise pixel locations  
  - ADB input commands simulate touch events on the source and destination squares  
  - Appropriate delays are added between actions  

### 6. Validation and Feedback Loop
• The bot implements a validation system to detect invalid moves:  
  - Compares the board position before and after move attempts  
  - Detects when the position doesn't change (indicating an invalid move)  
  - Maintains a set of invalid moves to avoid repeating them  
  - Escalates to more detailed prompts after multiple failures  
  - Adjusts randomness parameters to explore different move options  

## Image Processing Details

### YOLO-Based Chess Piece Recognition

The bot utilizes a sophisticated YOLO (You Only Look Once) model to recognize chess pieces:

• **Piece Classification**: Recognizes 12 different chess pieces plus empty squares:  
  - White pieces: pawn, knight, bishop, rook, queen, king  
  - Black pieces: pawn, knight, bishop, rook, queen, king  
  - Empty squares on both white and black backgrounds  

• **Training Process**:  
  - Uses reference images of chess pieces for training  
  - Applies data augmentation to improve recognition under different conditions  
  - Training creates a robust model that can handle various lighting conditions  

• **Detection Pipeline**:  
  1. The chessboard image is divided into 64 individual squares  
  2. Each square is analyzed independently by the YOLO model  
  3. The model predicts which piece (if any) is present on each square  
  4. Detection confidence is used to resolve ambiguities  
  5. The complete board state is assembled from individual square predictions  

• **FEN Generation**:  
  - Detected pieces are mapped to their FEN notation characters  
  - Empty squares are counted and represented by numbers  
  - Rows are separated by slashes  
  - Additional FEN components (active color, castling rights, etc.) are added  
  - The resulting FEN string represents the complete board state  

### Training Your Own YOLO Model

To train your own piece recognition model:

1. Prepare reference piece images:
   - Create a `reference_pieces` directory with folders for each piece type
   - Required folders: `white_pawn`, `white_knight`, `white_bishop`, `white_rook`, `white_queen`, `white_king`, `black_pawn`, `black_knight`, `black_bishop`, `black_rook`, `black_queen`, `black_king`, `white_empty`, `black_empty`
   - Add multiple reference images to each folder for better recognition

2. Run the training script:
   ```
   python src/yolo_train.py --epochs 30
   ```
   - This creates a dataset from your reference images with data augmentation
   - Trains a YOLO model optimized for chess piece recognition
   - Saves the trained model for use by the bot

### Visualizing Detection Results

For debugging and verification, you can visualize how the system detects pieces:

```
python src/yolo_visualizer.py samples/your_board_image.png
```

Options:
- `--confidence 0.35` - Adjust detection threshold
- `--model path/to/model.pt` - Use a custom model
- `--no-display` - Save without displaying visualization
- `--output custom_path.png` - Custom path to save visualization

### Improving Recognition

• **Confidence Threshold**: The detection confidence can be adjusted to balance between:  
  - Higher thresholds: Fewer false positives but might miss some pieces  
  - Lower thresholds: Better detection rate but might misidentify pieces  

• **Image Quality Factors**:  
  - Lighting: The chessboard should be well-lit without glare or shadows  
  - Contrast: Clear visual distinction between pieces and squares  
  - Alignment: Board should be properly aligned with the camera  
  - Visibility: All pieces should be clearly visible in the frame  

• **Troubleshooting Recognition Issues**:  
  - If pieces aren't recognized correctly, try visualizing detection results  
  - Adjust confidence thresholds for better detection  
  - Ensure proper lighting and camera positioning  
  - Calibrate the board coordinates in the configuration file  
  - Add more diverse reference images to the training dataset and retrain the model  
  - Increase training epochs for better results (e.g., `--epochs 50`)  
  - Data augmentation helps with different lighting conditions and angles  

## Setup & Configuration

1. Clone this repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Configure your settings in `config.py`:
   - Set your OpenAI API key
   - Adjust board coordinates based on your device
   - Check ADB configuration

4. Make sure your Android device is connected via ADB:
   ```
   adb devices
   ```

## Usage

1. Open the Lichess app on your Android device
2. Start a game or join an existing game
3. Run the bot:
   ```
   python main.py
   ```
4. The bot will automatically:
   - Take screenshots
   - Extract and analyze the chess position
   - Get move suggestions from OpenAI
   - Execute moves on your device
5. Press Ctrl+C to stop the bot

## Advanced Features

• **Error Handling**: Graceful recovery from network issues or invalid moves  
• **Adaptive Prompting**: Progressively more detailed instructions for challenging positions  
• **Move Validation**: Prevents repeated invalid moves through position comparison  
• **Minimal Logging**: Configurable verbosity with focus on essential information  
• **Modular Design**: Separate components for easy maintenance and extension  

## Notes

• Board coordinates need to be calibrated for your specific device  
• This is a sophisticated tool that combines computer vision, AI, and automation  
• The quality of move suggestions depends on the OpenAI model used  
• Performance may vary based on lighting conditions and board visibility  
• The YOLO model works best with clear, well-lit images of the chess board 
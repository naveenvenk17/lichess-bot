import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO

def extract_squares(board_img):
    """
    Extract individual squares from the chess board image
    """
    # Assuming the board is perfectly aligned and square
    height, width = board_img.shape[:2]
    square_size = min(height, width) // 8
    
    # Resize image to make squares perfect
    board_img = cv2.resize(board_img, (square_size * 8, square_size * 8))
    
    squares = []
    square_coords = []
    
    for row in range(8):
        for col in range(8):
            y = row * square_size
            x = col * square_size
            square = board_img[y:y+square_size, x:x+square_size]
            squares.append(square)
            square_coords.append((row, col))
            
    return board_img, squares, square_coords, square_size

def detect_pieces_with_yolo(model, squares, square_coords, conf=0.25, skip_prints=True):
    """
    Detect chess pieces using a YOLO model
    
    Args:
        model: YOLO model instance
        squares: List of square images
        square_coords: List of (row, col) coordinates for each square
        conf: Confidence threshold for detection
        skip_prints: Whether to skip printing detection details
        
    Returns:
        8x8 array representing the board with detected pieces
    """
    # Initialize empty board
    board = [[None for _ in range(8)] for _ in range(8)]
    
    # Process each square
    for idx, (square_img, (row, col)) in enumerate(zip(squares, square_coords)):
        # Run detection with verbose=False to suppress output
        results = model(square_img, conf=conf, verbose=False)[0]
        
        if len(results.boxes) > 0:
            # Get highest confidence prediction
            best_idx = results.boxes.conf.argmax().item()
            confidence = results.boxes.conf[best_idx].item()
            cls_id = int(results.boxes.cls[best_idx].item())
            piece_name = results.names[cls_id]
            
            # Store piece on board
            board[row][col] = piece_name
            
            # Print detection details only when specifically requested
            if not skip_prints:
                print(f"Row {row}, Col {col}: Detected {piece_name} with confidence {confidence:.4f}")
        else:
            # If nothing detected, assume empty square
            board[row][col] = "white_empty"
            
            if not skip_prints:
                print(f"Row {row}, Col {col}: No piece detected, assuming empty square")
    
    return board

def board_to_fen(board):
    """
    Convert board array to FEN string
    
    Args:
        board: 8x8 array representing the chess board with piece names
        
    Returns:
        FEN string representation of the board
    """
    # Dictionary to map class names to FEN characters
    class_to_fen = {
        'white_pawn': 'P',
        'white_knight': 'N',
        'white_bishop': 'B',
        'white_rook': 'R',
        'white_queen': 'Q',
        'white_king': 'K',
        'black_pawn': 'p',
        'black_knight': 'n',
        'black_bishop': 'b',
        'black_rook': 'r',
        'black_queen': 'q',
        'black_king': 'k',
        'white_empty': '.',
        'black_empty': '.'
    }
    
    fen_parts = []
    
    # Process each row
    for row in board:
        empty_count = 0
        row_fen = ""
        
        for cell in row:
            if cell in ['white_empty', 'black_empty'] or cell is None:
                empty_count += 1
            else:
                # If there were empty squares before this piece, add the count
                if empty_count > 0:
                    row_fen += str(empty_count)
                    empty_count = 0
                
                # Add the piece
                row_fen += class_to_fen.get(cell, '.')
        
        # If the row ends with empty squares
        if empty_count > 0:
            row_fen += str(empty_count)
        
        fen_parts.append(row_fen)
    
    # Join rows with slashes
    board_fen = '/'.join(fen_parts)
    
    # Add other FEN components (side to move, castling rights, etc.)
    # For simplicity, assume white to move, all castling rights, no en passant
    full_fen = f"{board_fen} w KQkq - 0 1"
    
    return full_fen

def visualize_detection(board_img, board, square_size):
    """
    Visualize the detected pieces on the board
    """
    vis_img = board_img.copy()
    
    # Map FEN characters to readable piece names
    piece_to_name = {
        'P': 'W-Pawn', 'N': 'W-Knight', 'B': 'W-Bishop', 'R': 'W-Rook', 'Q': 'W-Queen', 'K': 'W-King', 
        'p': 'B-Pawn', 'n': 'B-Knight', 'b': 'B-Bishop', 'r': 'B-Rook', 'q': 'B-Queen', 'k': 'B-King', 
        '.': ''
    }
    
    # Draw detected pieces
    for row in range(8):
        for col in range(8):
            y = row * square_size
            x = col * square_size
            
            piece = board[row][col]
            piece_name = piece_to_name.get(piece, '')
            
            # Draw rectangle around piece
            if piece != '.':
                color = (0, 255, 0) if piece.isupper() else (0, 0, 255)
                cv2.rectangle(vis_img, (x, y), (x + square_size, y + square_size), color, 2)
            
            # Draw piece name
            if piece != '.':
                font_scale = square_size / 300  # Smaller scale for longer text
                thickness = max(1, int(square_size / 100))
                
                # Calculate text size to center it
                text_size = cv2.getTextSize(piece_name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
                text_x = x + (square_size - text_size[0]) // 2
                text_y = y + (square_size + text_size[1]) // 2
                
                # Draw white background for text to make it more readable
                cv2.rectangle(vis_img, 
                              (text_x - 2, text_y - text_size[1] - 2),
                              (text_x + text_size[0] + 2, text_y + 2),
                              (0, 0, 0), -1)
                
                # Draw text
                cv2.putText(vis_img, piece_name, (text_x, text_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
            
            # Draw position coordinate in corner
            coord_text = f"{chr(97 + col)}{8 - row}"  # a8, b7, etc.
            cv2.putText(vis_img, coord_text, (x + 5, y + 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, square_size / 400, (255, 255, 0), 1)
    
    return vis_img

def process_board_image(image_path, model_path, confidence=0.3, visualize=True):
    """
    Process a chess board image and return its FEN representation using YOLO
    """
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
    
    # Convert to FEN
    fen = board_to_fen(board)
    
    # Visualize if requested
    if visualize:
        vis_img = visualize_detection(board_img, board, square_size)
        
        # Save visualization
        output_dir = "results"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{os.path.basename(image_path)}_detection.png")
        cv2.imwrite(output_path, vis_img)
        print(f"Visualization saved to {output_path}")
        
        # Display
        cv2.imshow("Detected Pieces", vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return fen

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert chess board image to FEN using YOLO')
    parser.add_argument('image_path', type=str, help='Path to chess board image')
    parser.add_argument('--model', type=str, 
                        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "chess_pieces", "weights", "best.pt"),
                        help='Path to trained YOLO model')
    parser.add_argument('--confidence', type=float, default=0.3, help='Detection confidence threshold')
    parser.add_argument('--no-visualize', action='store_true', help='Disable visualization')
    
    args = parser.parse_args()
    
    try:
        fen = process_board_image(args.image_path, args.model, args.confidence, not args.no_visualize)
        print(f"FEN: {fen}")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1) 
import cv2
import numpy as np
import os

def extract_chessboard(image_path, output_path=None, debug=False):
    """
    Extract just the chess board from an image, removing surrounding elements
    
    Args:
        image_path: Path to the input image
        output_path: Path to save the extracted board (if None, will use 'results/extracted_board.png')
        debug: Whether to show debug information and intermediate results
        
    Returns:
        The extracted board image as a numpy array
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Make a copy for visualization
    debug_img = img.copy() if debug else None
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply adaptive thresholding to get binary image
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Find contours
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Show binary image if in debug mode
    if debug:
        cv2.imshow("Binary Image", binary)
        cv2.waitKey(1000)
    
    # Find the largest contour (likely the chessboard)
    if not contours:
        raise ValueError("No contours found in the image")
    
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Approximate the contour to get straight edges
    epsilon = 0.1 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # Draw contour if in debug mode
    if debug:
        contour_img = img.copy()
        cv2.drawContours(contour_img, [approx], -1, (0, 255, 0), 3)
        cv2.imshow("Detected Contour", contour_img)
        cv2.waitKey(1000)
    
    # Check if we found a quadrilateral (4 corners)
    if len(approx) != 4:
        # If not exactly 4 corners, try to get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add some padding
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(img.shape[1] - x, w + padding * 2)
        h = min(img.shape[0] - y, h + padding * 2)
        
        # Extract the board region
        board = img[y:y+h, x:x+w]
    else:
        # Sort the points in clockwise order
        approx = sorted(approx, key=lambda x: x[0][0])  # Sort by x coordinate
        # Sort top and bottom separately by y coordinate
        left_points = sorted(approx[:2], key=lambda x: x[0][1])
        right_points = sorted(approx[2:], key=lambda x: x[0][1])
        
        ordered_points = np.array([
            left_points[0][0],  # top-left
            right_points[0][0],  # top-right
            right_points[1][0],  # bottom-right
            left_points[1][0]    # bottom-left
        ], dtype=np.float32)
        
        # Define the destination points for perspective transform
        # Make the board square
        max_side = max(
            np.linalg.norm(ordered_points[0] - ordered_points[1]),  # top side
            np.linalg.norm(ordered_points[1] - ordered_points[2]),  # right side
            np.linalg.norm(ordered_points[2] - ordered_points[3]),  # bottom side
            np.linalg.norm(ordered_points[3] - ordered_points[0])   # left side
        )
        
        dst_points = np.array([
            [0, 0],                # top-left
            [max_side, 0],         # top-right
            [max_side, max_side],  # bottom-right
            [0, max_side]          # bottom-left
        ], dtype=np.float32)
        
        # Get perspective transform matrix
        M = cv2.getPerspectiveTransform(ordered_points, dst_points)
        
        # Apply perspective transform
        board = cv2.warpPerspective(img, M, (int(max_side), int(max_side)))
    
    # Resize to square with size divisible by 8 (for chess squares)
    side = ((board.shape[0] + board.shape[1]) // 2) // 8 * 8
    board = cv2.resize(board, (side, side))
    
    # Save the result if output path is specified
    if output_path is None:
        os.makedirs("results", exist_ok=True)
        output_path = "results/extracted_board.png"
    
    cv2.imwrite(output_path, board)
    if debug:
        print(f"Extracted board saved to: {output_path}")
    
    # Show result if in debug mode
    if debug:
        cv2.imshow("Extracted Board", board)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return board

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract chessboard from image")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("--output", help="Path to save extracted board")
    parser.add_argument("--debug", action="store_true", help="Show debug information")
    
    args = parser.parse_args()
    
    try:
        extract_chessboard(args.image_path, args.output, args.debug)
    except Exception as e:
        print(f"Error: {e}")
        import sys
        sys.exit(1) 
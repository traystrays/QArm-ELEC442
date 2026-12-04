"""
Generates a Charuco board image for camera calibration, using Charuco DICT_5x5_100. 
"""

import cv2
import math
import argparse
import numpy as np

def generate_board(width_px, height_px, diagonal_in, square_size_cm):
    # 1. Calculate Pixels Per Inch (PPI)
    diagonal_px = math.sqrt(width_px**2 + height_px**2)
    ppi = diagonal_px / diagonal_in
    
    # 2. Convert target square size to pixels
    square_size_in = square_size_cm / 2.54
    square_size_px = square_size_in * ppi
    
    # 3. Leave a 10% margin so the board doesn't touch the screen edges
    avail_width_px = width_px * 0.90
    avail_height_px = height_px * 0.90
    
    # 4. Determine how many squares can fit
    squares_x = int(avail_width_px // square_size_px)
    squares_y = int(avail_height_px // square_size_px)
    
    # Marker length is conventionally 75% of the square length for ChArUco
    marker_size_cm = square_size_cm * 0.75
    
    square_length_m = square_size_cm / 100.0
    marker_length_m = marker_size_cm / 100.0
    
    # 5. Generate the ChArUco Board
    dict_type = cv2.aruco.DICT_5X5_100
    dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
    
    board_img_width = int(squares_x * square_size_px)
    board_img_height = int(squares_y * square_size_px)
    
    # Handle OpenCV version API differences (v4.7+ vs older)
    try:
        board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_length_m, marker_length_m, dictionary)
        img = board.generateImage((board_img_width, board_img_height))
    except AttributeError:
        board = cv2.aruco.CharucoBoard_create(squares_x, squares_y, square_length_m, marker_length_m, dictionary)
        img = board.draw((board_img_width, board_img_height))
        
    # 6. Pad with white to match the exact screen resolution
    canvas = np.ones((height_px, width_px), dtype=np.uint8) * 255
    start_y = (height_px - img.shape[0]) // 2
    start_x = (width_px - img.shape[1]) // 2
    canvas[start_y:start_y+img.shape[0], start_x:start_x+img.shape[1]] = img
    
    # 7. Save and Output
    filename = f"charuco_{squares_x}x{squares_y}_{square_size_cm}cm.png"
    cv2.imwrite(filename, canvas)
    
    print(f"--- ChArUco Board Generated Successfully ---")
    print(f"Image saved as: {filename}")
    print(f"Screen PPI: {ppi:.2f}\n")
    
    print(f"=== CALIBRATION PARAMETERS ===")
    print(f"Dictionary:     DICT_5X5_100")
    print(f"Squares X:      {squares_x}")
    print(f"Squares Y:      {squares_y}")
    print(f"Square Length:  {square_length_m:.4f} m  ({square_size_cm:.1f} cm)")
    print(f"Marker Length:  {marker_length_m:.4f} m  ({marker_size_cm:.2f} cm)")
    print(f"==============================")

if __name__ == "__main__":

    screen_w = int(input("Enter screen width in pixels: "))
    screen_h = int(input("Enter screen height in pixels: "))
    screen_d = int(input("Enter screen diagonal in inches: "))
    square_size = int(input("Enter desired checkerboard square size in cm (3 if unsure): "))
    
    generate_board(screen_w, screen_h, screen_d, square_size) 
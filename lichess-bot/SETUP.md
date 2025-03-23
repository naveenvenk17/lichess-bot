# Setup Guide for Lichess Bot

This guide will help you set up the Lichess Bot after cloning from Git.

## Initial Setup

1. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Configure your settings:
   - Copy the placeholder values in `config.py` and replace them with your actual values
   - If you have a backup configuration, you can copy values from there

## Required Configuration

### OpenAI API Key

1. Sign up for an OpenAI API key at https://platform.openai.com/
2. Replace the placeholder in `config.py`:
   ```python
   OPENAI_API_KEY = "your-openai-api-key-here"  # Replace with your actual API key
   ```

### Android Device Setup

1. Enable USB debugging on your Android device:
   - Go to Settings > About Phone
   - Tap "Build Number" 7 times to enable Developer Options
   - Go to Settings > System > Developer Options
   - Enable "USB Debugging"

2. Connect your device to the computer and authorize the connection

3. Verify the connection with ADB:
   ```
   adb devices
   ```

4. Configure your device ID in `config.py` (optional):
   ```python
   DEVICE_ID = "your-device-id"  # From the output of adb devices
   ```

### Board Coordinates

The bot needs to know the coordinates of the chess board on your screen. To set this up:

1. Take a screenshot of the Lichess app with the chess board visible:
   ```
   adb shell screencap -p /sdcard/screen.png
   adb pull /sdcard/screen.png
   ```

2. Open the screenshot in an image editor and note the pixel coordinates of:
   - Top-left corner of the chess board
   - Bottom-right corner of the chess board

3. Update the coordinates in `config.py`:
   ```python
   BOARD_TOP_LEFT = (x1, y1)  # Replace with your top-left coordinates
   BOARD_BOTTOM_RIGHT = (x2, y2)  # Replace with your bottom-right coordinates
   ```

## Using the Bot

1. Open the Lichess app on your device
2. Start a game
3. Run the bot:
   ```
   python main.py
   ```
4. The bot will automatically take screenshots, analyze the board, and make moves
5. Press Ctrl+C to stop the bot

## Troubleshooting

- If the bot cannot detect pieces correctly, try adjusting the CONFIDENCE value in config.py
- Make sure your screen is well lit and the chess board is clearly visible
- Verify that your ADB connection is stable
- Check that your device is authorized for USB debugging 
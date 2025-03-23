"""
Move Generator - Gets the best move for a given chess position using OpenAI
"""

import requests
import json
import config

def get_best_move(fen, invalid_moves=None, retry=False):
    """
    Get the best move from OpenAI for the given board position
    
    Args:
        fen: FEN string representing the board position
        invalid_moves: Set of previously tried invalid moves
        retry: Whether this is a retry after invalid moves
        
    Returns:
        The suggested move in coordinate notation (e.g., "g1f3")
    """
    # Initialize invalid moves set if None
    if invalid_moves is None:
        invalid_moves = set()
    
    # Prepare request to OpenAI
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.OPENAI_API_KEY}"
    }
    
    # Base prompt
    base_prompt = f"""
    You are a Grand Master chess engine. Given the following FEN position, provide the best legal move.
    FEN: {fen}
    
    Respond with just the move in coordinate notation (e.g., "e2e4" or "g1f3").
    Do not use Q to move the queen. Instead mention the queen's current position and the target position (e.g., "d1d4")
    Response should not include any of the following characters: ("N", "B", "R", "Q", "K", "P", "n", "r", "q", "k", "p","x")
    
    Response should be of the format `letter`-`number`-`letter`-`number`
    Do not use algebraic notation like "Nf3" or "e4 or d1xd". Double check if its legal and in the required format
    """
    
    # Add information about invalid moves if any exist
    if invalid_moves and len(invalid_moves) > 0:
        invalid_moves_str = ", ".join(invalid_moves)
        base_prompt += f"""
        
        The following moves have been tried and appear to be invalid: {invalid_moves_str}
        Please suggest a different legal move that is not in this list.
        """
    
    # For retry attempts, add more specific instructions
    if retry:
        base_prompt += f"""
        
        IMPORTANT: The previous move suggestions were invalid for this FEN: {fen}. Please carefully analyze the position and:
        1. Verify the move is legal according to chess rules
        2. Make sure pieces are actually on the squares you're suggesting
        3. Check for any pins, checks, or other restrictions
        4. Provide a completely different move than previously suggested
        """
    
    data = {
        "model": config.OPENAI_MODEL,
        "messages": [{"role": "user", "content": base_prompt}],
        "temperature": 0.3 if retry else 0.1  # Increase randomness a bit on retry
    }
    
    try:
        # Make API request
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            data=json.dumps(data)
        )
        
        response_data = response.json()
        move = response_data["choices"][0]["message"]["content"].strip()
        
        # Clean up response
        move = move.replace('"', '').replace("'", "").replace('-', '').replace(' ', '')
        
        # Validate move format
        if len(move) >= 4 and all(c.isalpha() or c.isdigit() for c in move[:4]):
            move = move[:4]  # Only take the first 4 characters (from-to squares)
            
            # Check if this is one of the invalid moves
            if move in invalid_moves:
                print(f"Move {move} was previously determined to be invalid, requesting a different move")
                return get_best_move(fen, invalid_moves, True)
            
            print(f"Move: {move}")
            return move
        else:
            print(f"Invalid move format: {move}")
            return None
    except Exception as e:
        print(f"Error getting move: {e}")
        return None 
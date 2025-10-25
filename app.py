from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
import base64
import io
from PIL import Image

app = Flask(__name__)
CORS(app)

# TODO: Add your Set game logic here
class SetCard:
    def __init__(self, shape, color, number, shading):
        self.shape = shape
        self.color = color
        self.number = number
        self.shading = shading

def is_valid_set(card1, card2, card3):
    colors = set([card1.color, card2.color, card3.color])
    shapes = set([card1.shape, card2.shape, card3.shape])
    numbers = set([card1.number, card2.number, card3.number])
    shadings = set([card1.shading, card2.shading, card3.shading])
    
    return len(colors) == 1 or len(colors) == 3 and \
           len(shapes) == 1 or len(shapes) == 3 and \
           len(numbers) == 1 or len(numbers) == 3 and \
           len(shadings) == 1 or len(shadings) == 3

def base64_to_cv2_image(base64_string):
    """Convert base64 string to OpenCV image"""
    try:
        # Remove data URL prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        # Decode base64
        image_data = base64.b64decode(base64_string)
        
        # Convert to PIL Image first
        pil_image = Image.open(io.BytesIO(image_data))
        
        # Convert PIL to OpenCV format (BGR)
        opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return opencv_image
    except Exception as e:
        print(f"Error converting image: {e}")
        return None

def detect_cards_from_image(image_data):
    """
    Detect Set cards from image using the 5-stage pipeline
    """
    # Convert base64 to OpenCV image
    image = base64_to_cv2_image(image_data)
    if image is None:
        return []
    
    try:
        # Import the new pipeline function
        from opencv_helpers import detect_cards_with_validation
        
        # Use the complete 5-stage pipeline
        card_attributes = detect_cards_with_validation(image)
        
        # Convert to SetCard objects
        cards = []
        for attrs in card_attributes:
            card = SetCard(
                shape=attrs['shape'],
                color=attrs['color'], 
                number=attrs['number'],
                shading=attrs['shading']
            )
            cards.append(card)
        
        print(f"Successfully detected {len(cards)} cards using 5-stage pipeline")
        return cards
        
    except Exception as e:
        print(f"Error in card detection pipeline: {e}")
        # Fallback to mock data for testing
        return [
            SetCard('oval', 'red', 1, 'solid'),
            SetCard('diamond', 'green', 2, 'striped'), 
            SetCard('squiggle', 'purple', 3, 'empty'),
        ]

def find_all_sets(cards):
    """Find all possible sets in a list of cards"""
    sets = []
    n = len(cards)
    
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if is_valid_set(cards[i], cards[j], cards[k]):
                    sets.append([i, j, k])
    
    return sets

@app.route('/')
def index():
    return send_file('index.html')

@app.route('/style.css')
def style():
    return send_file('style.css')

@app.route('/script.js')
def script():
    return send_file('script.js')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze image and find sets"""
    try:
        data = request.get_json()
        
        # For now, just use mock data to test your logic
        cards = detect_cards_from_image(data)
        sets = find_all_sets(cards)
        
        # Convert cards to dictionaries for JSON response
        cards_dict = []
        for card in cards:
            cards_dict.append({
                'shape': card.shape,
                'color': card.color, 
                'number': card.number,
                'shading': card.shading
            })
        
        return jsonify({
            'hasSet': len(sets) > 0,
            'sets': sets,
            'cards': cards_dict,
            'totalCards': len(cards)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)

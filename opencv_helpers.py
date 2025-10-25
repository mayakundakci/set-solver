"""
OpenCV helper functions for Set card detection
Use these functions in your detect_cards_from_image() function
"""

import cv2
import numpy as np

def preprocess_image(image):
    """Preprocess image for better card detection - adaptive approach"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise (adaptive kernel size)
    kernel_size = max(3, min(15, image.shape[0] // 100))  # Adaptive kernel size
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure odd number
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    
    # Try multiple preprocessing approaches
    results = []
    
    # Method 1: Adaptive threshold
    thresh1 = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    results.append(thresh1)
    
    # Method 2: Otsu's threshold
    _, thresh2 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(thresh2)
    
    # Method 3: Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)
    results.append(edges)
    
    # Return the method that finds the most reasonable number of contours
    best_result = thresh1  # Default
    best_score = 0
    
    for result in results:
        contours, _ = cv2.findContours(result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Score based on number of contours and their distribution
        if 3 <= len(contours) <= 20:  # Reasonable number of cards
            areas = [cv2.contourArea(c) for c in contours]
            if areas:
                # Check if areas are reasonably similar (cards should be similar size)
                mean_area = np.mean(areas)
                std_area = np.std(areas)
                if std_area / mean_area < 0.5:  # Not too much variation
                    score = len(contours) * (1 - std_area / mean_area)
                    if score > best_score:
                        best_score = score
                        best_result = result
    
    return best_result

def find_card_contours(image):
    """Find contours that could represent cards - Stage 1 implementation"""
    # Find contours
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return []
    
    # Calculate adaptive thresholds based on image size and contour areas
    image_area = image.shape[0] * image.shape[1]
    areas = [cv2.contourArea(c) for c in contours]
    
    # Adaptive area thresholds (percentage of image area)
    min_area = image_area * 0.001  # 0.1% of image
    max_area = image_area * 0.3    # 30% of image
    
    # Filter contours by area and rectangularity
    card_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Check if contour is roughly rectangular using contour approximation
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check rectangularity (should have 4 corners)
            if len(approx) >= 4:
                # Check aspect ratio - Set cards are typically 1.4-1.6 ratio
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                if 1.2 < aspect_ratio < 1.8:  # More specific to Set cards
                    # Check if it's roughly rectangular (not too irregular)
                    rect_area = w * h
                    contour_area = cv2.contourArea(contour)
                    if contour_area / rect_area > 0.7:  # At least 70% filled
                        card_contours.append(contour)
    
    return card_contours

def extract_card_perspective(card_region, contour):
    """Extract and rectify card using perspective correction - Stage 1"""
    # Get the four corners of the card
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    # Ensure we have exactly 4 corners
    if len(approx) != 4:
        # If not 4 corners, use bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        return card_region[y:y+h, x:x+w]
    
    # Order the corners: top-left, top-right, bottom-right, bottom-left
    corners = order_points(approx.reshape(4, 2))
    
    # Define the target rectangle (200x300 for Set cards)
    width, height = 200, 300
    dst_points = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)
    
    # Get perspective transform matrix
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_points)
    
    # Apply perspective correction
    rectified = cv2.warpPerspective(card_region, matrix, (width, height))
    
    return rectified

def order_points(pts):
    """Order points in the order: top-left, top-right, bottom-right, bottom-left"""
    # Initialize ordered points
    rect = np.zeros((4, 2), dtype=np.float32)
    
    # Sum and difference of coordinates
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    
    # Top-left point has smallest sum
    rect[0] = pts[np.argmin(s)]
    
    # Bottom-right point has largest sum
    rect[2] = pts[np.argmax(s)]
    
    # Top-right point has smallest difference
    rect[1] = pts[np.argmin(diff)]
    
    # Bottom-left point has largest difference
    rect[3] = pts[np.argmax(diff)]
    
    return rect

def detect_color(card_region):
    """Detect the color of symbols on the card - adaptive approach"""
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(card_region, cv2.COLOR_BGR2HSV)
    
    # Analyze the image to adapt color ranges
    h_channel = hsv[:, :, 0]
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]
    
    # Adaptive saturation and value thresholds based on image characteristics
    mean_s = np.mean(s_channel)
    mean_v = np.mean(v_channel)
    
    # Adjust thresholds based on image brightness and saturation
    s_threshold = max(30, mean_s * 0.3)  # Adaptive saturation threshold
    v_threshold = max(30, mean_v * 0.3)  # Adaptive value threshold
    
    # Define adaptive color ranges in HSV
    color_ranges = {
        'red': [(0, s_threshold, v_threshold), (10, 255, 255)],
        'green': [(40, s_threshold, v_threshold), (80, 255, 255)],
        'purple': [(130, s_threshold, v_threshold), (170, 255, 255)]
    }
    
    # Also try wider ranges for difficult lighting
    color_ranges_wide = {
        'red': [(0, 20, 20), (20, 255, 255)],
        'green': [(35, 20, 20), (85, 255, 255)],
        'purple': [(125, 20, 20), (175, 255, 255)]
    }
    
    # Try both normal and wide ranges
    for ranges in [color_ranges, color_ranges_wide]:
        color_counts = {}
        for color_name, (lower, upper) in ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            count = cv2.countNonZero(mask)
            color_counts[color_name] = count
        
        # If we found a clear winner, return it
        if color_counts:
            max_count = max(color_counts.values())
            if max_count > card_region.shape[0] * card_region.shape[1] * 0.01:  # At least 1% of pixels
                return max(color_counts, key=color_counts.get)
    
    # Fallback: analyze dominant colors in the image
    return analyze_dominant_color(card_region)

def analyze_dominant_color(card_region):
    """Fallback method to analyze dominant color"""
    # Convert to RGB for easier analysis
    rgb = cv2.cvtColor(card_region, cv2.COLOR_BGR2RGB)
    
    # Reshape image to be a list of pixels
    pixels = rgb.reshape(-1, 3)
    
    # Find the most common color (excluding white/black backgrounds)
    # Filter out very light or very dark pixels
    mask = (pixels.mean(axis=1) > 50) & (pixels.mean(axis=1) < 200)
    colored_pixels = pixels[mask]
    
    if len(colored_pixels) == 0:
        return 'red'  # Default fallback
    
    # Find dominant color
    dominant_color = np.mean(colored_pixels, axis=0)
    
    # Classify based on RGB values
    r, g, b = dominant_color
    
    if r > g and r > b:
        return 'red'
    elif g > r and g > b:
        return 'green'
    else:
        return 'purple'

def detect_number_of_symbols(card_region):
    """Stage 2a: Detect number of symbols using connected components"""
    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
    
    # Apply adaptive thresholding to get binary image
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Morphological operations to clean up the image
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    
    # Filter components by area (remove noise and background)
    card_area = card_region.shape[0] * card_region.shape[1]
    min_symbol_area = card_area * 0.01  # 1% of card area
    max_symbol_area = card_area * 0.3   # 30% of card area
    
    symbol_count = 0
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        if min_symbol_area < area < max_symbol_area:
            symbol_count += 1
    
    # Ensure we get a valid count (1, 2, or 3)
    if symbol_count == 0:
        # Fallback: use contour method
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        symbol_contours = [c for c in contours if cv2.contourArea(c) > min_symbol_area]
        symbol_count = min(len(symbol_contours), 3)  # Cap at 3
    
    return max(1, min(3, symbol_count))  # Ensure 1-3 range

def detect_color_classical(card_region):
    """Stage 2b: Detect color using HSV analysis of symbol regions"""
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(card_region, cv2.COLOR_BGR2HSV)
    
    # Create mask for non-white/non-black regions (symbols)
    # White background mask
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    
    # Black background mask
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 50])
    black_mask = cv2.inRange(hsv, lower_black, upper_black)
    
    # Combine masks to get symbol regions
    symbol_mask = cv2.bitwise_not(cv2.bitwise_or(white_mask, black_mask))
    
    if cv2.countNonZero(symbol_mask) == 0:
        return 'red'  # Default fallback
    
    # Extract symbol regions
    symbol_hsv = cv2.bitwise_and(hsv, hsv, mask=symbol_mask)
    
    # Define color ranges in HSV
    color_ranges = {
        'red': [(0, 50, 50), (10, 255, 255)],
        'green': [(40, 50, 50), (80, 255, 255)],
        'purple': [(130, 50, 50), (170, 255, 255)]
    }
    
    # Also try wider ranges for difficult lighting
    color_ranges_wide = {
        'red': [(0, 30, 30), (20, 255, 255)],
        'green': [(35, 30, 30), (85, 255, 255)],
        'purple': [(125, 30, 30), (175, 255, 255)]
    }
    
    # Try both normal and wide ranges
    for ranges in [color_ranges, color_ranges_wide]:
        color_counts = {}
        for color_name, (lower, upper) in ranges.items():
            mask = cv2.inRange(symbol_hsv, np.array(lower), np.array(upper))
            count = cv2.countNonZero(mask)
            color_counts[color_name] = count
        
        # If we found a clear winner, return it
        if color_counts:
            max_count = max(color_counts.values())
            if max_count > cv2.countNonZero(symbol_mask) * 0.1:  # At least 10% of symbol pixels
                return max(color_counts, key=color_counts.get)
    
    # Fallback: analyze dominant hue
    return analyze_dominant_hue(symbol_hsv)

def analyze_dominant_hue(hsv_image):
    """Analyze dominant hue from HSV image"""
    # Extract hue channel
    hue = hsv_image[:, :, 0]
    
    # Remove zero values (background)
    hue_nonzero = hue[hue > 0]
    
    if len(hue_nonzero) == 0:
        return 'red'  # Default
    
    # Calculate histogram of hue values
    hist = cv2.calcHist([hue_nonzero.astype(np.uint8)], [0], None, [180], [0, 180])
    
    # Find peak hue
    peak_hue = np.argmax(hist)
    
    # Classify based on hue ranges
    if 0 <= peak_hue <= 20 or 160 <= peak_hue <= 180:
        return 'red'
    elif 40 <= peak_hue <= 80:
        return 'green'
    else:
        return 'purple'

def detect_shape_and_count(card_region):
    """Legacy function - now uses Stage 2 methods"""
    number = detect_number_of_symbols(card_region)
    # For now, return a default shape - this will be replaced by ML classifier
    shape = 'oval'  # Will be determined by ML in Stage 3
    return shape, number

def extract_symbol_regions(card_region):
    """Stage 3a: Extract individual symbol regions for ML classification"""
    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding to get binary image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours of symbols
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area
    card_area = card_region.shape[0] * card_region.shape[1]
    min_symbol_area = card_area * 0.01
    max_symbol_area = card_area * 0.3
    
    symbol_regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_symbol_area < area < max_symbol_area:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Add padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(card_region.shape[1] - x, w + 2 * padding)
            h = min(card_region.shape[0] - y, h + 2 * padding)
            
            # Extract symbol region
            symbol_region = card_region[y:y+h, x:x+w]
            if symbol_region.size > 0:
                symbol_regions.append(symbol_region)
    
    return symbol_regions

def preprocess_symbol_for_ml(symbol_region, target_size=(64, 64)):
    """Preprocess symbol region for ML classifier"""
    # Resize to target size
    resized = cv2.resize(symbol_region, target_size)
    
    # Convert to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    # Normalize to 0-1 range
    normalized = gray.astype(np.float32) / 255.0
    
    # Add channel dimension for CNN
    return normalized.reshape(1, target_size[0], target_size[1], 1)

def classify_shape_and_shading_ml(symbol_region):
    """Stage 3b: ML classifier for shape and shading using trained EfficientNet"""
    try:
        # Try to use trained EfficientNet model
        from efficientnet_model import SetCardEfficientNet
        
        # Load model if not already loaded
        if not hasattr(classify_shape_and_shading_ml, 'efficientnet_model'):
            classify_shape_and_shading_ml.efficientnet_model = SetCardEfficientNet()
            if os.path.exists('set_card_efficientnet.h5'):
                classify_shape_and_shading_ml.efficientnet_model.load_model('set_card_efficientnet.h5')
                print("✅ Loaded trained EfficientNet model")
            else:
                print("⚠️  No trained EfficientNet model found, using rule-based fallback")
                classify_shape_and_shading_ml.efficientnet_model = None
        
        # Use EfficientNet if available
        if classify_shape_and_shading_ml.efficientnet_model is not None:
            shape, shading, confidence = classify_shape_and_shading_ml.efficientnet_model.predict_symbol(symbol_region)
            if confidence > 0.7:  # Higher confidence threshold for EfficientNet
                print(f"🎯 EfficientNet prediction: {shape}_{shading} (confidence: {confidence:.3f})")
                return shape, shading
            else:
                print(f"⚠️  Low EfficientNet confidence ({confidence:.3f}), using fallback")
        
    except Exception as e:
        print(f"⚠️  EfficientNet prediction failed: {e}, using fallback")
    
    # Fallback to rule-based approach
    return classify_shape_and_shading_rule_based(symbol_region)

def classify_shape_and_shading_rule_based(symbol_region):
    """Rule-based fallback for shape and shading classification"""
    gray = cv2.cvtColor(symbol_region, cv2.COLOR_BGR2GRAY)
    
    # Shape detection using contour analysis
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return 'oval', 'solid'  # Default
    
    # Use largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Shape classification based on contour properties
    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # Calculate various shape features
    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)
    x, y, w, h = cv2.boundingRect(largest_contour)
    aspect_ratio = w / h
    
    # Shape classification
    if len(approx) <= 3:
        shape = 'diamond'
    elif len(approx) == 4 and aspect_ratio > 0.8 and aspect_ratio < 1.2:
        shape = 'squiggle'
    else:
        shape = 'oval'
    
    # Shading classification
    std_dev = np.std(gray)
    mean_intensity = np.mean(gray)
    
    if mean_intensity < 100:
        shading = 'solid'
    elif std_dev < 30:
        shading = 'empty'
    else:
        shading = 'striped'
    
    return shape, shading

def detect_shape_and_shading_ml(card_region):
    """Stage 3: ML-assisted shape and shading detection"""
    symbol_regions = extract_symbol_regions(card_region)
    
    if not symbol_regions:
        return 'oval', 'solid'  # Default
    
    # Classify each symbol and take majority vote
    shapes = []
    shadings = []
    
    for symbol_region in symbol_regions:
        shape, shading = classify_shape_and_shading_ml(symbol_region)
        shapes.append(shape)
        shadings.append(shading)
    
    # Majority vote
    from collections import Counter
    final_shape = Counter(shapes).most_common(1)[0][0]
    final_shading = Counter(shadings).most_common(1)[0][0]
    
    return final_shape, final_shading

def detect_shading(card_region):
    """Legacy function - now uses Stage 3 ML approach"""
    _, shading = detect_shape_and_shading_ml(card_region)
    return shading

def detect_card_attributes_pipeline(card_region):
    """Stage 4: Hybrid pipeline - Classical CV + EfficientNet"""
    try:
        # Stage 2: Classical CV for number and color (reliable)
        number = detect_number_of_symbols(card_region)
        color = detect_color_classical(card_region)
        
        # Stage 3: EfficientNet for shape and shading (hard problems)
        shape, shading = detect_shape_and_shading_ml(card_region)
        
        # Validate results
        if validate_card_attributes(number, color, shape, shading):
            return {
                'number': number,      # Classical CV
                'color': color,        # Classical CV
                'shape': shape,        # EfficientNet
                'shading': shading,    # EfficientNet
                'confidence': calculate_confidence(card_region, number, color, shape, shading)
            }
        else:
            return None
            
    except Exception as e:
        print(f"Error in hybrid card attribute detection: {e}")
        return None

def validate_card_attributes(number, color, shape, shading):
    """Stage 5a: Validate detected card attributes"""
    # Check if all attributes are valid
    valid_numbers = [1, 2, 3]
    valid_colors = ['red', 'green', 'purple']
    valid_shapes = ['oval', 'diamond', 'squiggle']
    valid_shadings = ['solid', 'striped', 'empty']
    
    return (number in valid_numbers and 
            color in valid_colors and 
            shape in valid_shapes and 
            shading in valid_shadings)

def calculate_confidence(card_region, number, color, shape, shading):
    """Stage 5b: Calculate confidence score for detection"""
    confidence = 1.0
    
    # Reduce confidence based on image quality
    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
    
    # Check image sharpness (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 100:  # Blurry image
        confidence *= 0.7
    
    # Check contrast
    contrast = np.std(gray)
    if contrast < 30:  # Low contrast
        confidence *= 0.8
    
    # Check if we detected reasonable number of symbols
    if number == 0 or number > 3:
        confidence *= 0.5
    
    return max(0.0, min(1.0, confidence))

def detect_cards_with_validation(image):
    """Stage 5: Complete pipeline with validation and post-processing"""
    # Preprocess image
    processed = preprocess_image(image)
    
    # Find card contours
    contours = find_card_contours(processed)
    
    if len(contours) < 3:  # Too few cards detected
        print("Too few cards detected, trying looser thresholds...")
        # Try with looser thresholds
        processed_loose = cv2.adaptiveThreshold(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 5
        )
        contours = find_card_contours(processed_loose)
    
    cards = []
    for i, contour in enumerate(contours):
        # Extract card with perspective correction
        x, y, w, h = cv2.boundingRect(contour)
        card_region = image[y:y+h, x:x+w]
        
        if card_region.size == 0:
            continue
        
        # Apply perspective correction
        rectified_card = extract_card_perspective(card_region, contour)
        
        # Detect attributes using full pipeline
        attributes = detect_card_attributes_pipeline(rectified_card)
        
        if attributes and attributes['confidence'] > 0.5:  # Only keep high-confidence detections
            cards.append(attributes)
            print(f"Card {i+1}: {attributes}")
        else:
            print(f"Card {i+1}: Low confidence or invalid attributes")
    
    # Post-processing validation
    if len(cards) < 3:
        print(f"Warning: Only detected {len(cards)} cards, expected 3+")
    elif len(cards) > 16:
        print(f"Warning: Detected {len(cards)} cards, expected ≤16")
    
    return cards

# Updated example usage:
"""
def detect_cards_from_image(image_data):
    image = base64_to_cv2_image(image_data)
    if image is None:
        return []
    
    # Use the complete pipeline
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
    
    return cards
"""

import cv2
import numpy as np
import math

# --- 1. Define the Region of Interest (ROI) ---
x_roi, y_roi = 100, 100
w_roi, h_roi = 300, 300
roi_end_x = x_roi + w_roi
roi_end_y = y_roi + h_roi

# --- IMPORTANT: HSV Skin Color Range ---
lower_skin = np.array([0, 20, 70], dtype=np.uint8)
upper_skin = np.array([20, 255, 255], dtype=np.uint8)

# Define the kernel for morphological operations (a 5x5 square matrix of ones)
kernel = np.ones((5, 5), np.uint8)

# --- GLOBAL VARIABLES FOR SMOOTHING ---
# Store a history of gestures to smooth out detection jitter
SMOOTHING_FRAMES = 12
gesture_history = []

# --- UTILITY FUNCTION FOR ANGLE CALCULATION ---
def calculate_angle(p1, p2, p3):
    """Calculates the angle (in degrees) between three points (p2 is the vertex)."""
    # Use array notation for coordinates
    a = np.array(p1)
    b = np.array(p2)
    c = np.array(p3)

    # Calculate vectors
    ba = a - b
    bc = c - b

    # Calculate the cosine of the angle using the dot product formula: a . b = |a||b|cos(theta)
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    
    # Handle floating point inaccuracies that may cause cosine_angle to be slightly outside [-1, 1]
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0) 

    # Calculate angle in radians and convert to degrees
    angle_rad = np.arccos(cosine_angle)
    angle_deg = np.degrees(angle_rad)
    return angle_deg

# --- FINGER DETECTION CORE LOGIC (Updated with Angle Check) ---
def analyze_gesture(mask, roi):
    """
    Performs contour finding, convex hull, defect analysis, and finger counting.
    Returns the identified gesture label and the modified ROI image.
    """
    gesture_label = "No Hand Detected"
    
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        max_contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(max_contour) > 10000:
            
            # Draw the main contour on the ROI (Green Outline)
            cv2.drawContours(roi, [max_contour], 0, (0, 255, 0), 2)
            
            hull_indices = cv2.convexHull(max_contour, returnPoints=False)
            defects = cv2.convexityDefects(max_contour, hull_indices)

            hull = cv2.convexHull(max_contour)
            cv2.drawContours(roi, [hull], 0, (0, 0, 255), 2)

            count_defects = 0
            
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    
                    start = tuple(max_contour[s][0])
                    end = tuple(max_contour[e][0])
                    far = tuple(max_contour[f][0])
                    
                    distance = d / 256.0 
                    
                    # NEW LOGIC: Calculate the angle at the deepest defect point ('far')
                    angle = calculate_angle(start, far, end)

                    # A critical heuristic: defect must be deep AND sharp (small angle)
                    # We count defects deeper than 20 AND sharper than 90 degrees
                    if distance > 20 and angle < 90: 
                        count_defects += 1
                        
                        # Draw a red circle on the deepest point of the valley (the defect)
                        cv2.circle(roi, far, 5, [0, 0, 255], -1) 
            
            # 5. Mapping Defects to Gestures
            # With the angle check, the defect count should be more stable and directly related to raised fingers.
            finger_count = count_defects + 1
            
            # Refined mapping logic based on defects (valleys)
            if count_defects == 0:
                # If area is large but no defects: could be a flat palm or a fist
                # Since we already checked area, we'll assume a single shape (Fist/One)
                finger_count = 1
                
            elif count_defects == 1:
                # One valley is often between two fingers (V-sign)
                finger_count = 2 

            elif count_defects == 2:
                # Two valleys means three raised fingers
                finger_count = 3
            
            elif count_defects == 3:
                # Three valleys means four raised fingers
                finger_count = 4 
                
            elif count_defects >= 4:
                # Four or more valleys means five raised fingers
                finger_count = 5 
                
            # Final check and mapping to common signs
            if finger_count == 1:
                gesture_label = "FIST/ONE"
            elif finger_count == 2:
                gesture_label = "PEACE/V"
            elif finger_count == 3:
                gesture_label = "THREE"
            elif finger_count == 4:
                gesture_label = "FOUR"
            elif finger_count == 5:
                gesture_label = "OPEN HAND"
            else:
                gesture_label = "UNKNOWN"
            
            # --- SUPER/OK/THUMBS-UP Logic (More complex gestures need more checks) ---
            # For simplicity right now, we keep the basic mapping, but this is where
            # you would add logic for specific signs (e.g., if finger_count == 1 AND
            # the fingertip is above the center of the palm, it's THUMBS UP)

    
    # We return the label *before* smoothing
    return gesture_label, roi

# --- 2. Initialize Video Capture ---
cap = cv2.VideoCapture(0)

print("Starting webcam feed... Press 'q' to exit. Try holding your hand steady to see the smoothing work.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error reading frame from webcam.")
        break

    frame = cv2.flip(frame, 1)

    # --- 3. Extract the ROI (The section we focus on) ---
    roi = frame[y_roi:roi_end_y, x_roi:x_roi + w_roi]

    # -----------------------------------------------------------------
    # --- PHASE 1: SEGMENTATION (Mask Generation) ---
    # -----------------------------------------------------------------

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Morphological Operations (Clean-up)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)

    # -----------------------------------------------------------------
    # --- PHASE 2: GEOMETRIC ANALYSIS ---
    # -----------------------------------------------------------------
    
    # Get the raw detection from the current frame
    current_gesture, analyzed_roi = analyze_gesture(mask, roi)

    # -----------------------------------------------------------------
    # --- PHASE 3: TEMPORAL SMOOTHING (New Logic) ---
    # -----------------------------------------------------------------

    # 1. Add current gesture to history
    gesture_history.append(current_gesture)
    
    # 2. Keep the history list at the defined size
    if len(gesture_history) > SMOOTHING_FRAMES:
        gesture_history.pop(0) # Remove the oldest entry
        
    # 3. Find the most common gesture (the mode) in the history
    # This prevents the label from jumping around rapidly.
    if gesture_history:
        # Simple manual mode calculation:
        counts = {}
        for item in gesture_history:
            counts[item] = counts.get(item, 0) + 1
        
        # Get the item with the maximum count
        stabilized_gesture = max(counts, key=counts.get)
    else:
        stabilized_gesture = "Initializing..."
        
    # --- Update Display with Stabilized Label ---
    # Clear the old text and draw the stabilized text on the ROI
    # Note: We must re-draw the text because analyze_gesture already put the UNSTABILIZED label there.
    cv2.putText(analyzed_roi, "          ", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2) # Erase old text
    cv2.putText(analyzed_roi, stabilized_gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)


    # Re-apply the analyzed_roi back to the main frame
    frame[y_roi:roi_end_y, x_roi:x_roi + w_roi] = analyzed_roi
    
    # --- 4. Visual Feedback ---
    cv2.rectangle(frame, (x_roi, y_roi), (roi_end_x, roi_end_y), (0, 255, 0), 2)
    
    # Display the final frame
    cv2.imshow('Hand Detector - Stabilized Output', frame)
    # Display the binary mask for debugging segmentation
    cv2.imshow('Hand Mask (Binary)', mask)
    
    # Exit condition
    if cv2.waitKey(1) == ord('q'):
        break

# --- 5. Cleanup ---
cap.release()
cv2.destroyAllWindows()
print("Application closed.")

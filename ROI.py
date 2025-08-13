import cv2
import numpy as np

def extract_disease_roi(image_path, debug=False):
    img = cv2.imread(image_path)
    orig = img.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Step 1: Leaf mask
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([85, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))

    # Step 2: Disease colors inside leaf
    hsv_leaf = cv2.cvtColor(cv2.bitwise_and(img, img, mask=leaf_mask), cv2.COLOR_BGR2HSV)
    lower_yellow = np.array([15, 50, 50])
    upper_yellow = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv_leaf, lower_yellow, upper_yellow)

    lower_gray = np.array([0, 0, 60])
    upper_gray = np.array([180, 60, 200])
    gray_mask = cv2.inRange(hsv_leaf, lower_gray, upper_gray)

    disease_mask = cv2.bitwise_or(yellow_mask, gray_mask)

    # Step 3: Merge small regions
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))

    # Step 4: Find largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(disease_mask, connectivity=8)
    if num_labels <= 1:
        return None, None

    # Largest component index (ignore background label 0)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    largest_component = np.uint8(labels == largest_label) * 255

    # Step 5: Get bounding box (4 points)
    contours, _ = cv2.findContours(largest_component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box = np.intp(box)  # updated to avoid np.int0 deprecation

    # Step 6: Crop ROI
    x, y, w, h = cv2.boundingRect(c)
    roi = orig[y:y+h, x:x+w]

    if debug:
        debug_img = orig.copy()
        cv2.drawContours(debug_img, [box], 0, (0, 0, 255), 2)
        return roi, debug_img

    return roi, box



# Example usage:
roi, debug_view = extract_disease_roi("Dataset/DB1/archive/Bacterialblight/BACTERAILBLIGHT3_096.jpg", debug=True)
if roi is not None:
    cv2.imshow("Detected Disease ROI", roi)
    cv2.imshow("Debug View", debug_view)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

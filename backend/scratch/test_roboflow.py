import sys
import os
import cv2

# Add backend to path to import detector
sys.path.append(os.path.join(os.getcwd(), "backend"))

from detector import HelmetDetector

def test_cloud_detection(image_path):
    print(f"Testing Cloud Detection on: {image_path}")
    detector = HelmetDetector()
    
    # Run detection
    try:
        annotated, records = detector.detect_image(image_path)
        print("\n[SUCCESS] Detection Results:")
        for r in records:
            print(f"- {r['class']} (Conf: {r['confidence']}) at {r['bbox']}")
            
        # Save output to verify visually
        out_path = "cloud_test_result.jpg"
        cv2.imwrite(out_path, annotated)
        print(f"\nAnnotated image saved to: {out_path}")
    except Exception as e:
        print(f"\n[FAILED] Error during detection: {e}")

if __name__ == "__main__":
    test_img = r"C:\Users\ACER\OneDrive\Desktop\DIP_PROJECT\Media\riders_2.jpg"
    test_cloud_detection(test_img)

import cv2
import numpy as np

class FaceTracker:
    def __init__(self):
        # Initialize cascade classifiers
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Thresholds
        self.LEFT_EYE_CLOSED_THRESHOLD = 0.5
        self.RIGHT_EYE_CLOSED_THRESHOLD = 0.5
        self.face_center_tolerance = 0.2

    def get_face_direction(self, face_x, face_y, face_w, face_h, frame_width):
        """
        Determine if face is facing the camera by analyzing face position.
        Returns True if facing camera (centered), False otherwise.
        """
        try:
            # Calculate face center
            face_center_x = face_x + face_w / 2
            frame_center_x = frame_width / 2
            
            # Calculate deviation from center
            deviation = abs(face_center_x - frame_center_x) / frame_width
            
            # Face is considered facing if centered horizontally
            is_facing = deviation < self.face_center_tolerance
            
            # Return facing status and angle
            angle = (face_center_x - frame_center_x) / (frame_width / 2)
            
            return is_facing, angle, 0
        except Exception as e:
            print(f"Error in get_face_direction: {e}")
            return False, 0, 0

    def calculate_eye_aspect_ratio(self, roi):
        """Calculate Eye Aspect Ratio (EAR) to detect if eyes are open or closed."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold to detect pupil/eye opening
            _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
            
            # Calculate the ratio of dark pixels (closed eye indicator)
            dark_pixels = np.count_nonzero(thresh)
            total_pixels = thresh.size
            
            # Aspect ratio: higher = more open
            aspect_ratio = dark_pixels / total_pixels if total_pixels > 0 else 0
            
            return aspect_ratio
        except Exception as e:
            print(f"Error calculating aspect ratio: {e}")
            return 0

    def run(self):
        """Main loop for face tracking."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot open camera")
            print("\nOn macOS, you need to grant camera permissions to Terminal/Python:")
            print("1. Go to System Preferences > Security & Privacy > Camera")
            print("2. Add Terminal (or your IDE) to the allowed apps")
            print("3. Then run the script again")
            return
        
        print("Face Tracker Started")
        print("Press 'Q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read frame")
                break
            
            # Flip the frame horizontally for a selfie-view display
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            
            # Convert to grayscale for cascade classifier
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                # Get the first (largest) face
                (x, y, fw, fh) = faces[0]
                
                # Get face direction
                is_facing, h_angle, v_angle = self.get_face_direction(x, y, fw, fh, w)
                
                # Set color based on facing direction
                if is_facing:
                    color = (0, 255, 0)  # Green for facing
                    text = "FACING CAMERA"
                    text_color = (0, 255, 0)
                else:
                    color = (0, 0, 255)  # Red for not facing
                    text = "NOT FACING"
                    text_color = (0, 0, 255)
                
                # Draw bounding box with thicker lines
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 3)
                
                # Detect eyes within face region
                face_roi = gray[y:y+fh, x:x+fw]
                eyes = self.eye_cascade.detectMultiScale(face_roi)
                
                # Draw eyes and calculate aspect ratio
                avg_ear = 0
                for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):  # Take up to 2 eyes
                    eye_x = x + ex
                    eye_y = y + ey
                    
                    # Draw eye rectangle
                    cv2.rectangle(frame, (eye_x, eye_y), (eye_x + ew, eye_y + eh), (255, 0, 0), 2)
                    
                    # Calculate eye aspect ratio
                    eye_roi = frame[eye_y:eye_y+eh, eye_x:eye_x+ew]
                    ear = self.calculate_eye_aspect_ratio(eye_roi)
                    avg_ear += ear
                
                if len(eyes) > 0:
                    avg_ear /= len(eyes[:2])
                
                # Display information
                cv2.putText(frame, text, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
                
                cv2.putText(frame, f"H-Angle: {h_angle:.2f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                cv2.putText(frame, f"Eye Ratio: {avg_ear:.2f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Eye status
                if avg_ear < self.LEFT_EYE_CLOSED_THRESHOLD:
                    eye_status = "EYES CLOSED"
                    eye_color = (0, 0, 255)
                else:
                    eye_status = "EYES OPEN"
                    eye_color = (0, 255, 0)
                
                cv2.putText(frame, eye_status, (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, eye_color, 2)
            else:
                cv2.putText(frame, "No face detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Display the frame
            cv2.imshow("Face Tracker - Eye Lid Detection", frame)
            
            # Break loop with 'Q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("Face Tracker Stopped")


if __name__ == "__main__":
    tracker = FaceTracker()
    tracker.run()

import tellopy
import av
import cv2
import numpy as np
import time

drone = tellopy.Tello()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

try:
    drone.connect()
    drone.wait_for_connection(60.0)
    container = av.open(drone.get_video_stream())
    drone.takeoff()

    frame_skip = 300
    for frame in container.decode(video=0):
        if frame_skip > 0:
            frame_skip -= 1
            continue

        image = cv2.cvtColor(np.array(frame.to_image()), cv2.COLOR_RGB2BGR)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            (x, y, w, h) = faces[0] 
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            print("Face detected! Moving forward...")

            drone.forward(30)
            time.sleep(0.5)
            drone.forward(0) 
        else:
            print("No face detected. Spinning...")
            drone.clockwise(5)
            time.sleep(0.3)
            drone.clockwise(0)

        cv2.imshow('Tello Camera', image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            drone.land()
            break

except Exception as e:
    print(f"Error: {e}")

finally:
    drone.quit()
    cv2.destroyAllWindows()


# """
# Full Exam Proctoring Mode
# Records video and generates final report
# """

# import cv2
# import time
# from datetime import datetime
# from pathlib import Path
# from cheating_detection import CheatingDetector
# import winsound


# def run_exam(student_id="STUDENT_001", duration_minutes=5):
#     """Run full proctored exam"""
    
#     # Setup
#     session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
#     save_dir = Path("exam_sessions") / f"{student_id}_{session_id}"
#     save_dir.mkdir(parents=True, exist_ok=True)
    
#     print("=" * 70)
#     print("ONLINE EXAM PROCTORING SYSTEM")
#     print("=" * 70)
#     print(f"Student ID: {student_id}")
#     print(f"Session: {session_id}")
#     print(f"Duration: {duration_minutes} minutes")
#     print("=" * 70)
#     print("\n⚠️  EXAM RULES:")
#     print("1. Stay facing the camera at all times")
#     print("2. Keep your face centered on screen")
#     print("3. No other people allowed in room")
#     print("4. No phones, books, or notes")
#     print("5. Violations are recorded with timestamps")
#     print("\nPress SPACE when ready to start...")
    
#     # Wait for ready
#     temp = cv2.VideoCapture(0, cv2.CAP_DSHOW)
#     while True:
#         ret, frame = temp.read()
#         if ret:
#             frame = cv2.flip(frame, 1)
#             cv2.putText(frame, "Press SPACE to start exam", (50, 100),
#                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#             cv2.putText(frame, "Position your face in center", (50, 150),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
#             cv2.imshow('Exam Setup', frame)
#         if cv2.waitKey(1) & 0xFF == ord(' '):
#             break
#     temp.release()
#     cv2.destroyAllWindows()
    
#     # Countdown
#     print("\nStarting in...")
#     for i in range(3, 0, -1):
#         print(f"  {i}...")
#         winsound.Beep(800, 200)
#         time.sleep(1)
#     winsound.Beep(1200, 500)  # Start beep
    
#     # Start exam
#     print("\n🟢 EXAM STARTED - Good luck!")
    
#     detector = CheatingDetector()
#     cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
#     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
#     # Video recorder
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     video_path = save_dir / "exam_video.mp4"
#     out = cv2.VideoWriter(str(video_path), fourcc, 20.0, (640, 480))
    
#     end_time = time.time() + (duration_minutes * 60)
#     frame_count = 0
    
#     try:
#         while time.time() < end_time:
#             ret, frame = cap.read()
#             if not ret:
#                 continue
            
#             frame = cv2.flip(frame, 1)
#             frame_count += 1
            
#             # Detect cheating
#             annotated = detector.detect(frame)
            
#             # Add exam info
#             remaining = int(end_time - time.time())
#             mins, secs = divmod(remaining, 60)
            
#             h, w = annotated.shape[:2]
#             cv2.rectangle(annotated, (0, 0), (w, 120), (0, 0, 0), -1)
#             cv2.putText(annotated, f"EXAM IN PROGRESS", (10, 40),
#                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#             cv2.putText(annotated, f"Time: {mins:02d}:{secs:02d}", (10, 80),
#                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#             # cv2.putText(annotated, message, (10, 115),
#             #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
#             # Record and display
#             out.write(annotated)
#             cv2.imshow('EXAM - Press Q to end early', annotated)
            
#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 print("\n🟡 Exam ended by student")
#                 break
        
#         else:
#             print("\n🟢 EXAM TIME COMPLETED!")
#             winsound.Beep(1200, 500)
    
#     finally:
#         cap.release()
#         out.release()
#         cv2.destroyAllWindows()
        
#         # Save report
#         report = detector.get_report()
#         report_path = save_dir / "report.txt"
#         with open(report_path, 'w') as f:
#             f.write(f"STUDENT: {student_id}\n")
#             f.write(f"SESSION: {session_id}\n")
#             f.write(f"DURATION: {duration_minutes} minutes\n")
#             f.write(f"FRAMES: {frame_count}\n")
#             f.write("=" * 50 + "\n")
#             f.write(report)
        
#         # Print summary
#         print(f"\n{'=' * 70}")
#         print(f"✅ EXAM SESSION SAVED")
#         print(f"Location: {save_dir}")
#         print(f"Video: {video_path}")
#         print(f"Report: {report_path}")
#         print(f"\n{report}")
#         print(f"{'=' * 70}")


# if __name__ == "__main__":
#     import sys
#     student = sys.argv[1] if len(sys.argv) > 1 else "STUDENT_001"
#     minutes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
#     run_exam(student, minutes)












































"""
Full Exam Proctoring Mode
Records video and generates final report
"""

import cv2
import time
from datetime import datetime
from pathlib import Path
from cheating_detection import CheatingDetector
import winsound


def run_exam(student_id="STUDENT_001", duration_minutes=10):   # ✅ CHANGED TO 10 MINUTES
    """Run full proctored exam"""
    
    # Setup
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path("exam_sessions") / f"{student_id}_{session_id}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("ONLINE EXAM PROCTORING SYSTEM")
    print("=" * 70)
    print(f"Student ID: {student_id}")
    print(f"Session: {session_id}")
    print(f"Duration: {duration_minutes} minutes")
    print("=" * 70)
    print("\n⚠️  EXAM RULES:")
    print("1. Stay facing the camera at all times")
    print("2. Keep your face centered on screen")
    print("3. No other people allowed in room")
    print("4. No phones, books, or notes")
    print("5. Violations are recorded with timestamps")
    print("\nPress SPACE when ready to start...")
    
    # Wait for ready
    temp = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    while True:
        ret, frame = temp.read()
        if ret:
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, "Press SPACE to start exam", (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Position your face in center", (50, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # ✅ FULLSCREEN WINDOW ADDED
            cv2.namedWindow('Exam Setup', cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty('Exam Setup', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            
            cv2.imshow('Exam Setup', frame)

        if cv2.waitKey(1) & 0xFF == ord(' '):
            break
    temp.release()
    cv2.destroyAllWindows()
    
    # Countdown
    print("\nStarting in...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        winsound.Beep(800, 200)
        time.sleep(1)
    winsound.Beep(1200, 500)  # Start beep
    
    # Start exam
    print("\n🟢 EXAM STARTED - Good luck!")
    
    detector = CheatingDetector()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Video recorder
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = save_dir / "exam_video.mp4"
    out = cv2.VideoWriter(str(video_path), fourcc, 20.0, (640, 480))
    
    end_time = time.time() + (duration_minutes * 60)
    frame_count = 0
    
    try:
        while time.time() < end_time:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            frame_count += 1
            
            # Detect cheating
            annotated = detector.detect(frame)
            
            # Add exam info
            remaining = int(end_time - time.time())
            mins, secs = divmod(remaining, 60)
            
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, 0), (w, 120), (0, 0, 0), -1)
            cv2.putText(annotated, f"EXAM IN PROGRESS", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated, f"Time: {mins:02d}:{secs:02d}", (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Record and display
            out.write(annotated)
            
            # ✅ FULLSCREEN WINDOW ADDED HERE
            cv2.namedWindow('EXAM - Press Q to end early', cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty('EXAM - Press Q to end early', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            
            cv2.imshow('EXAM - Press Q to end early', annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n🟡 Exam ended by student")
                break
        
        else:
            print("\n🟢 EXAM TIME COMPLETED!")
            winsound.Beep(1200, 500)
    
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Save report
        report = detector.get_report()
        report_path = save_dir / "report.txt"
        with open(report_path, 'w') as f:
            f.write(f"STUDENT: {student_id}\n")
            f.write(f"SESSION: {session_id}\n")
            f.write(f"DURATION: {duration_minutes} minutes\n")
            f.write(f"FRAMES: {frame_count}\n")
            f.write("=" * 50 + "\n")
            f.write(report)
        
        # Print summary
        print(f"\n{'=' * 70}")
        print(f"✅ EXAM SESSION SAVED")
        print(f"Location: {save_dir}")
        print(f"Video: {video_path}")
        print(f"Report: {report_path}")
        print(f"\n{report}")
        print(f"{'=' * 70}")


if __name__ == "__main__":
    import sys
    student = sys.argv[1] if len(sys.argv) > 1 else "STUDENT_001"
    minutes = 10   # ✅ DEFAULT SET TO 10 MINUTES
    run_exam(student, minutes)
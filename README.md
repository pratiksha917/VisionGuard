# VisionGuard
# VisionGuard: AI-Based Workplace Safety Monitoring System

VisionGuard is an AI-powered workplace safety monitoring application designed to help identify Personal Protective Equipment (PPE) compliance in workplace images and videos.

Built using Python, YOLO (Ultralytics), OpenCV, and Streamlit, the system detects safety equipment such as helmets and safety vests, associates detected PPE with workers, and generates person-wise safety status.

### Key Features
- Helmet and safety vest detection.
- Person-wise PPE association.
- Safety status classification:
  - SAFE
  - HELMET MISSING
  - VEST MISSING
  - SAFETY VIOLATION
- Image detection (JPG, JPEG, PNG).
- Video detection (MP4, AVI).
- Adjustable confidence and association thresholds.
- Visual output with bounding boxes, confidence scores, and safety summaries.

### Technologies Used
- Python
- YOLO (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Pandas

### Project Objective
To develop an AI-based solution that assists workplace safety monitoring by automating PPE detection and identifying potential safety violations, reducing the need for continuous manual inspection.

**VisionGuard aims to make workplace safety monitoring smarter, faster, and more efficient.**

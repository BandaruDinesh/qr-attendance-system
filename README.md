# QR Attendance System with Machine Learning

A GitHub-ready Flask project that combines **QR code verification** and **face-based identity matching** to prevent proxy attendance. The system supports user registration, QR generation, face sample uploads, model training, attendance marking, and reporting.

## Features
- Register students or employees
- Generate unique QR codes per user
- Upload face samples and train a KNN-based face classifier
- Upload a live face image and QR image to mark attendance
- Reject attendance when face and QR do not belong to the same user
- View attendance history and summary reports

## Tech Stack
- Flask
- OpenCV
- scikit-learn
- SQLite by default (can be switched to MySQL via `DATABASE_URL`)
- QRCode generation with `qrcode`
- Bootstrap UI

## Project Structure
```text
qr-attendance-system/
├── app.py
├── config.py
├── models.py
├── requirements.txt
├── services/
│   ├── face_service.py
│   └── qr_service.py
├── templates/
├── static/
├── data/
├── instance/
└── tests/
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open:
```text
http://127.0.0.1:5000
```

## How to Use
1. Register a user on the **Users** page.
2. Download or open the generated QR code.
3. Upload multiple clear face images on the **Face Samples** page.
4. Train the face model.
5. Go to **Attendance** and upload:
   - a fresh face photo
   - the matching QR image
6. The system marks attendance only if both checks match the same user.

## Switch to MySQL
Replace the database URL with a MySQL URI before running:

```bash
set DATABASE_URL=mysql+pymysql://username:password@localhost/attendance_db
```

If you use MySQL, also install:
```bash
pip install pymysql
```

## Notes
- This project uses a lightweight KNN face classifier for a demo-friendly portfolio project.
- For production use, replace it with a stronger embedding pipeline.
- Clear, front-facing images improve detection quality.

## Resume-Friendly Highlights
- ML-based face recognition
- QR cross-validation to prevent proxy attendance
- Real-time attendance dashboard and reports
- Flask + database-backed admin workflow

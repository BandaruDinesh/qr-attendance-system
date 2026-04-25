from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for

from config import Config, DATA_DIR, QR_DIR
from models import AttendanceRecord, FaceSample, User, db
from services.face_service import predict_user, save_face_samples, train_model
from services.qr_service import build_qr_image, decode_qr_from_image, generate_qr_token


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)

    with app.app_context():
        db.create_all()

    @app.route("/")
    def index():
        user_count = User.query.count()
        attendance_count = AttendanceRecord.query.count()
        latest_records = (
            AttendanceRecord.query.order_by(AttendanceRecord.marked_at.desc()).limit(10).all()
        )
        return render_template(
            "index.html",
            user_count=user_count,
            attendance_count=attendance_count,
            latest_records=latest_records,
        )

    @app.route("/users", methods=["GET", "POST"])
    def users():
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            role = request.form.get("role", "student").strip()
            if not full_name or not email:
                flash("Name and email are required.", "danger")
                return redirect(url_for("users"))
            if User.query.filter_by(email=email).first():
                flash("A user with that email already exists.", "warning")
                return redirect(url_for("users"))

            token = generate_qr_token()
            qr_filename = f"{email.replace('@', '_at_')}.png"
            qr_path = build_qr_image(token, QR_DIR / qr_filename)
            user = User(full_name=full_name, email=email, role=role, qr_token=token, qr_path=Path(qr_path).name)
            db.session.add(user)
            db.session.commit()
            flash("User registered and QR code generated.", "success")
            return redirect(url_for("users"))

        all_users = User.query.order_by(User.created_at.desc()).all()
        return render_template("users.html", users=all_users)

    @app.route("/face-samples", methods=["GET", "POST"])
    def face_samples():
        users = User.query.order_by(User.full_name.asc()).all()
        if request.method == "POST":
            user_id = request.form.get("user_id", type=int)
            if not user_id:
                flash("Please select a user.", "danger")
                return redirect(url_for("face_samples"))
            files = request.files.getlist("face_images")
            try:
                paths = save_face_samples(user_id, files)
                for path in paths:
                    db.session.add(FaceSample(user_id=user_id, file_path=path))
                db.session.commit()
                flash(f"Saved {len(paths)} face sample(s).", "success")
            except ValueError as exc:
                flash(str(exc), "danger")
            return redirect(url_for("face_samples"))

        samples = FaceSample.query.order_by(FaceSample.created_at.desc()).all()
        return render_template("face_samples.html", users=users, samples=samples)

    @app.route("/train-model", methods=["POST"])
    def train_face_model():
        try:
            sample_count, class_count = train_model()
            flash(f"Face model trained with {sample_count} images across {class_count} user(s).", "success")
        except ValueError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("face_samples"))

    @app.route("/attendance", methods=["GET", "POST"])
    def attendance():
        result = None
        if request.method == "POST":
            face_image = request.files.get("face_image")
            qr_image = request.files.get("qr_image")
            if not face_image or not qr_image or not face_image.filename or not qr_image.filename:
                flash("Please upload both a face image and a QR image.", "danger")
                return redirect(url_for("attendance"))

            uploads_dir = DATA_DIR / "verification_uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            face_path = uploads_dir / f"face_{datetime.utcnow().timestamp()}_{face_image.filename.replace(' ', '_')}"
            qr_path = uploads_dir / f"qr_{datetime.utcnow().timestamp()}_{qr_image.filename.replace(' ', '_')}"
            face_image.save(face_path)
            qr_image.save(qr_path)

            try:
                qr_token = decode_qr_from_image(str(qr_path))
                qr_user = User.query.filter_by(qr_token=qr_token).first()
                if not qr_user:
                    raise ValueError("QR token is invalid or does not match any registered user.")

                predicted_user_id, confidence = predict_user(str(face_path))
                predicted_user = User.query.get(predicted_user_id)
                qr_verified = predicted_user is not None and predicted_user.id == qr_user.id
                status = "present" if qr_verified else "rejected"
                note = (
                    "Attendance verified using face + QR match."
                    if qr_verified
                    else f"Face matched {predicted_user.full_name if predicted_user else 'unknown'} but QR belonged to {qr_user.full_name}."
                )

                record = AttendanceRecord(
                    user_id=qr_user.id,
                    predicted_name=predicted_user.full_name if predicted_user else "Unknown",
                    confidence=confidence,
                    qr_verified=qr_verified,
                    status=status,
                    note=note,
                )
                db.session.add(record)
                db.session.commit()
                result = {
                    "qr_user": qr_user,
                    "predicted_user": predicted_user,
                    "confidence": round(confidence * 100, 2),
                    "status": status,
                    "note": note,
                }
                flash("Attendance processed successfully." if qr_verified else "Attendance rejected due to QR/face mismatch.", "success" if qr_verified else "warning")
            except ValueError as exc:
                flash(str(exc), "danger")
            finally:
                if face_path.exists():
                    os.remove(face_path)
                if qr_path.exists():
                    os.remove(qr_path)

        records = AttendanceRecord.query.order_by(AttendanceRecord.marked_at.desc()).limit(20).all()
        return render_template("attendance.html", result=result, records=records)

    @app.route("/reports")
    def reports():
        records = AttendanceRecord.query.order_by(AttendanceRecord.marked_at.desc()).all()
        summary = {
            "present": sum(1 for record in records if record.status == "present"),
            "rejected": sum(1 for record in records if record.status == "rejected"),
            "total": len(records),
        }
        return render_template("reports.html", records=records, summary=summary)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)

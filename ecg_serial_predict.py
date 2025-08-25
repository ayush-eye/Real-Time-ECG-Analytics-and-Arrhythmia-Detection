import serial
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import time
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
from datetime import datetime
from fpdf import FPDF

# Load the model
model = tf.keras.models.load_model("ecg_model.h5")

# Serial port setup
ser = serial.Serial('COM3', 115200)
print("[INFO] Connected to COM3")

# Constants
WINDOW_SIZE = 250
PREDICT_SIZE = 234
BUFFER_SIZE = 1000
SAMPLING_RATE = 360  # in Hz

# Buffers
buffer_size = 500
ecg_data = deque(maxlen=buffer_size)
heart_rates = deque(maxlen=300)

# Flags
email_sent = False

# Email credentials
from_email = "ayushdhewale82@gmail.com"
password = "wqdh adnb vqiv eddv"
to_email = "ayushdhewale@gmail.com"

# Get user/patient details
patient_name = input("Enter Patient Name: ")
patient_age = input("Enter Age: ")
patient_gender = input("Enter Gender (M/F): ")
patient_address = input("Enter Address: ")



def generate_pdf(name, age, gender, address, prediction_label, heart_rate, ecg_latest_value, ecg_plot_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Arial", 'B', 20)
    pdf.set_text_color(30, 30, 120)
    pdf.cell(0, 15, "ECG Monitoring Report", ln=True, align='C')
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", '', 12)
    pdf.ln(5)

    # Patient Information Box
    pdf.set_fill_color(245, 245, 245)
    pdf.set_draw_color(180, 180, 180)
    pdf.set_line_width(0.3)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Patient Information", ln=True, fill=True)
    pdf.set_font("Arial", '', 12)
    pdf.cell(40, 10, "Name:")
    pdf.cell(0, 10, name, ln=True)
    pdf.cell(40, 10, "Age:")
    pdf.cell(0, 10, age, ln=True)
    pdf.cell(40, 10, "Gender:")
    pdf.cell(0, 10, gender.upper(), ln=True)
    pdf.cell(40, 10, "Address:")
    pdf.multi_cell(0, 10, address)
    pdf.ln(5)

    # Divider
    pdf.set_draw_color(160, 160, 160)
    pdf.set_line_width(0.2)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # Report Details
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Date:")
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), ln=True)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Prediction:")
    pdf.set_font("Arial", '', 12)
    if prediction_label.lower() == "normal":
        pdf.set_text_color(0, 150, 0)
    else:
        pdf.set_text_color(200, 0, 0)
    pdf.cell(0, 10, prediction_label, ln=True)
    pdf.set_text_color(0, 0, 0)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Heart Rate:")
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"{heart_rate} BPM", ln=True)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Latest ECG Value:")
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, str(ecg_latest_value), ln=True)

    pdf.ln(10)

    # ECG Plot
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "ECG Signal Plot:", ln=True)
    pdf.image(ecg_plot_path, x=15, w=180)  # center and stretch nicely

    # Footer
    pdf.set_y(-36)
    pdf.set_font("Arial", 'I', 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, "This report is generated automatically by ECG Monitoring System.", ln=True, align='C')
    pdf.cell(0, 10, "For clinical use only. Contact: https://rubyhall.com/", ln=True, align='C')

    filename = "ecg_report.pdf"
    pdf.output(filename)
    print(f"[INFO] PDF report generated: {filename}")
    return filename


#mail
def send_email_with_pdf(to_email, pdf_path):
    try:
        msg = MIMEMultipart()
        msg['From'] = from_email
        msg['To'] = to_email
        msg['Subject'] = "ECG Monitoring Report"

        body = "Attached is the ECG monitoring report."
        msg.attach(MIMEText(body, 'plain'))

        with open(pdf_path, "rb") as file:
            part = MIMEApplication(file.read(), Name="ecg_report.pdf")
            part['Content-Disposition'] = 'attachment; filename="ecg_report.pdf"'
            msg.attach(part)

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(from_email, password)
        server.send_message(msg)
        server.quit()
        print(f"[INFO] Email sent to {to_email}")
    except Exception as e:
        print(f"[ERROR] Failed to send email: {e}")


# Initialize plot
plt.style.use('ggplot')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
line1, = ax1.plot([], [], lw=1.5)
line2, = ax2.plot([], [], lw=1.5)
ax1.set_title("Real-time ECG Signal")
ax1.set_ylabel("Amplitude")
ax2.set_title("Heart Rate Over Time")
ax2.set_ylabel("BPM")
ax2.set_xlabel("Time (s)")

# Text elements
prediction_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=12, color='blue', verticalalignment='top')
ecg_value_text = ax1.text(0.02, 0.88, '', transform=ax1.transAxes, fontsize=11, color='black', verticalalignment='top')
heart_rate_text = ax2.text(0.02, 0.95, '', transform=ax2.transAxes, fontsize=12, color='green', verticalalignment='top')

# Class labels
class_names = ["Normal", "Arrhythmia"]

# Animation update
def update(frame):
    global email_sent
    try:
        line = ser.readline().decode('utf-8').strip()
        print(f"Serial Data: {line}")

        if line:
            try:
                value = int(line)
                ecg_data.append(value)
                print(f"Appended Value: {value}")

                # Update ECG plot
                x = list(range(len(ecg_data)))
                line1.set_data(x, list(ecg_data))
                ax1.set_xlim(0, len(ecg_data))
                ax1.set_ylim(min(ecg_data) - 100, max(ecg_data) + 100)

                # Dummy heart rate (replace with real calculation if needed)
                bpm = 75
                heart_rates.append(bpm)
                line2.set_data(range(len(heart_rates)), list(heart_rates))
                ax2.set_xlim(0, len(heart_rates))
                ax2.set_ylim(50, 150)

                # Update texts
                ecg_value_text.set_text(f"ECG Value: {value}")
                heart_rate_text.set_text(f"Heart Rate: {bpm} BPM")

                if len(ecg_data) >= PREDICT_SIZE:
                    segment = np.array(list(ecg_data)[-PREDICT_SIZE:], dtype=np.float32)
                    segment = (segment - np.mean(segment)) / np.std(segment)
                    segment = np.expand_dims(segment, axis=0)
                    segment = np.expand_dims(segment, axis=-1)

                    prediction = model.predict(segment, verbose=0)
                    class_index = np.argmax(prediction)
                    predicted_label = class_names[class_index]
                    prediction_text.set_text(f"Prediction: {predicted_label}")
                    prediction_text.set_color('blue' if predicted_label == "Normal" else 'red')

                    if not email_sent:
                        # Save the current ECG plot as an image
                        plot_filename = "ecg_plot.png"
                        fig.savefig(plot_filename)
                        filename = generate_pdf(patient_name, patient_age, patient_gender, patient_address, predicted_label, bpm, value, plot_filename)

                        send_email_with_pdf(to_email, filename)
                        email_sent = True

            except ValueError:
                print(f"Non-integer data received: {line}")

    except Exception as e:
        print(f"[ERROR] {e}")


# Start animation
ani = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
plt.tight_layout()
plt.show()


# DeskAlign – AI-Powered Real-Time Posture Monitoring System

DeskAlign is a multimodal posture-monitoring system designed to identify incorrect sitting posture and encourage healthier sitting habits among people who spend extended periods working at desks.

## Project Overview

DeskAlign combines two independent sensing modalities:

1. **Webcam-based posture detection:** Uses OpenCV and MediaPipe to analyse body landmarks and identify posture deviations.
2. **FSR-based posture detection:** Uses four Force Sensitive Resistors connected to an ESP32 to analyse seat-pressure distribution. A Random Forest classifier identifies sitting posture.

The outputs are integrated through a fusion module and displayed on a local Flask dashboard.

## Features

- Real-time webcam-based posture monitoring.
- Four-sensor FSR pressure monitoring.
- Random Forest classification.
- Detection of correct sitting, forward slouching, backward slouching, left leaning, right leaning and an empty chair.
- Multimodal posture fusion.
- Flask-based monitoring dashboard.
- Sound alerts and independent module controls.

## Technology Stack

- Python
- OpenCV
- MediaPipe
- NumPy and Pandas
- Scikit-learn
- Flask
- ESP32
- Force Sensitive Resistors (FSRs)
- Bluetooth Serial Communication
- HTML, CSS and JavaScript

## Hardware

- ESP32 development board
- Four FSR sensors
- Four 10 kΩ resistors
- Connecting wires
- Computer with webcam

### FSR Sensor Placement

| Sensor | Position |
|---|---|
| S1 | Right-back |
| S2 | Left-back |
| S3 | Right-front |
| S4 | Left-front |

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/DeskAlign.git
cd DeskAlign
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements-dashboard.txt
```

## Running the Project

1. Connect and power the ESP32.
2. Ensure the Bluetooth outgoing COM port is configured correctly.
3. Activate the Python virtual environment.
4. Run:

```bash
python dashboard_app.py
```

5. Open the dashboard:

```text
http://127.0.0.1:5000
```

## Project Limitations

- The current FSR dataset was collected from one participant.
- Sensor readings can be affected by physical placement and pressure response.
- The system is an academic prototype and is not a medical diagnostic device.

## Project Information

**Project Code:** CPG 2026-112

**Institution:** Thapar Institute of Engineering and Technology

**Domains:** Health Tech, Data Analytics

**Mentors:** Dr. Sushma Jain and Dr. Mansi Sharma

## Contributors

- Kinshuk Kala
- Arnav Jain
- Ojus Aggarwal
- Md. Ibtesam
- Daksh Raj

---

Developed as a Capstone Project.

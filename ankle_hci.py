
# -*- coding: utf-8 -*-
"""
ankle_hci.py - Therapist-facing HCI prototype for ankle rehabilitation.
Updated with Windowed App constraints (Fixed Size & No Maximize).
"""

# This code is same as ankle_hci, and same as testingnew26 in linux

import subprocess
import sys, time, threading, json, math, os, csv
from datetime import datetime
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QComboBox,
    QSpinBox, QTextEdit, QFileDialog, QLineEdit, QFormLayout, QTabWidget, QSizePolicy,
    QRadioButton, QGroupBox
)
from PyQt5.QtCore import QTimer, Qt, QObject, pyqtSignal

from PyQt5.QtGui import QTextCursor

import pyqtgraph as pg

DARK_THEME_STYLE = """
QWidget {
    background-color: #0d1117;
    color: #c9d1d9;
    font-family: 'Segoe UI', sans-serif;
}
QComboBox:hover {
    background-color: #1f2937; /* Navy/Dark Blue shade */
    border: 1px solid #58a6ff;
}
QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border-radius: 7px;
    border: 2px solid #58a6ff;
    background-color: #0d1117;
}
QRadioButton::indicator:checked {
    background-color: #ff0000;
    border: 2px solid #ff0000;
}
QRadioButton {
    color: #c9d1d9;
}
QRadioButton:checked {
    color: #ff0000;
    font-weight: bold;
}
QGroupBox {
    border: 1px solid #30363d;
    border-radius: 4px;
    margin-top: 15px;
    background-color: #161b22;
    font-weight: bold;
    color: #58a6ff;
    text-transform: uppercase;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
QLineEdit, QSpinBox, QComboBox, QTextEdit {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 3px;
    padding: 4px;
    color: white;
}
QGroupBox#EventLogBox {
    margin-top: 10px;
    padding-top: 5px;
    margin-bottom: 0px;
}
QTextEdit {
    background-color: #0d1117; 
    border: 1px solid #30363d;
    border-radius: 3px;
    padding: 4px;
    color: #00FF00;
    font-family: 'Courier New';
    font-size: 12px;
}
QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 6px;
    color: #58a6ff;
}
QPushButton#start_btn { background-color: #238636; color: white; border: none; font-weight: bold;}
QPushButton#stop_btn { background-color: #da3633; color: white; border: none; font-weight: bold;}
"""

try:
    import odrive
    from odrive.enums import *
    HAVE_ODRIVE = True
except ImportError:
    HAVE_ODRIVE = False
    print("WARNING: odrive module not found. Install with 'pip install odrive'.")
# Hardware Constants
MOTOR_PARAMS = {
    0: {'gr': 64.0, 'kt': 0.136}, # PF/DF
    1: {'gr': 39.0, 'kt': 0.120}, # INV/EV
    2: {'gr': 36.0, 'kt': 0.110}  # ABD/ADD
}
EFFICIENCY = 0.85

# PDF report
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as pdf_canvas
    HAVE_REPORTLAB = True
except Exception:
    HAVE_REPORTLAB = False

# -------------------------
# History Manager Feature
# -------------------------
class HistoryManager:
    """Handles persistent storage and comparison of patient session summaries."""
    def __init__(self, filename="patient_history.csv"):
        self.filename = filename
        self.headers = ["Date", "PatientID", "DOF", "ROM", "PeakTorque", "Reps", "RMSE", "PeakIq", "PeakVelocity"]
        if not os.path.exists(self.filename) or os.path.getsize(self.filename) == 0:
            with open(self.filename, mode='w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.headers)
                writer.writeheader()

    def save_session_summary(self, patient_id, summary, dof_text="Unknown"):
        with open(self.filename, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.headers)
            writer.writerow({
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "PatientID": patient_id,
                "DOF": dof_text,
                "ROM": round(summary['ROM'], 2),
                "PeakTorque": round(summary['peak_torque'], 2),
                "Reps": summary['reps'],
                "RMSE": round(summary['rmse'], 2),
                "PeakIq": round(summary['peak_iq'], 2),
                "PeakVelocity": round(summary['peak_vel'], 2),
            })

    def get_last_session(self, patient_id, dof_text=None):
        last_record = None
        if not os.path.exists(self.filename):
            return None
        with open(self.filename, mode='r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Use .get() to prevent KeyError crashes on old files
                if row.get("PatientID") == patient_id:
                    # If a DOF is provided, ONLY look at history for that specific DOF
                    if dof_text and row.get("DOF") != dof_text:
                        continue
                    last_record = row
        return last_record
    
class LogStream(QObject):
    """Signals to the GUI when new text arrives."""
    text_written = pyqtSignal(str)
    def write(self, text): self.text_written.emit(str(text))
    def flush(self): pass

class TeeStream:
    """Splits output to both the terminal and the GUI."""
    def __init__(self, original_stream, log_stream):
        self.original = original_stream
        self.log = log_stream
    def write(self, text):
        self.original.write(text) # Terminal
        self.log.write(text)      # GUI
    def flush(self):
        self.original.flush()
        
# -------------------------
# ODrive Hardware Manager
# -------------------------
class ODriveManager:
    """
    Manages Two ODrive connections and runs the high-frequency control loop.
    """
    def __init__(self):
        self.odrv0 = None # First ODrive (Dual Axis)
        self.odrv1 = None # Second ODrive
        self.axis = None  # The currently active axis object
        self.running = False
        self.thread = None
        self.emitter = None
        
        # Control parameters
        self.kp_pos = 2.5
        self.vel_limit = 50.0
        self.current_lim = 10.0
        
        # State
        self.start_time = 0.0
        self.active_dof = 0       # 0=DF/PF, 1=INV/EV, 2=ABD/ADD
        self.target_amp = 15.0    # Degrees

        self.loop_benchmark_rows = []
        self._last_loop_perf_ns = None

    def register_callback(self, emitter):
        self.emitter = emitter

    def connect_with_timeout(self, serial, timeout=5):
        start_time = time.time()

        while time.time() - start_time < timeout:
            try:
                drv = odrive.find_any(serial_number=serial, timeout=1)
                if drv:
                    return drv
            except:
                pass

        return None

    def connect(self):
        SERIAL_A = "206031995553"
        SERIAL_B = "208D398D5453"

        print("Searching for ODrive A...")
        self.odrv0 = self.connect_with_timeout(SERIAL_A, timeout=5)
        print("Searching for ODrive B...")
        self.odrv1 = self.connect_with_timeout(SERIAL_B, timeout=5)

        if self.odrv0 and self.odrv1:
            print("Both ODrives connected.")
            self.configure_axes() 
            return 0  # no error

    def configure_axes(self):
        """Applies motor tunings with specific tuning for the ABD/ADD axis (Axis 0)."""
        if not self.odrv0 or not self.odrv1: return

        try:
            # 1. Map the physical axes
            axis0 = self.odrv0.axis0 # ABD/ADD
            axis1 = self.odrv0.axis1 # INV/EV
            axis2 = self.odrv1.axis1 # DF/PF

            # 2. Configuring Axis 1 and 2 with my current settings
            for ax in [axis1, axis2]:
                ax.motor.config.current_lim = 15.0         
                ax.motor.config.current_lim_margin = 18.0  
                ax.controller.config.vel_limit = 55.0      
                ax.motor.config.pre_calibrated = True
                ax.encoder.config.mode = ENCODER_MODE_INCREMENTAL
                ax.encoder.config.cpr = 4000
                ax.controller.config.control_mode = CONTROL_MODE_VELOCITY_CONTROL
                ax.controller.config.input_mode = INPUT_MODE_VEL_RAMP 
                ax.controller.config.vel_ramp_rate = 20.0
                ax.controller.config.vel_gain = 0.06
                ax.controller.config.vel_integrator_gain = 0.09

            # 3. Configure Axis 0 (ABD/ADD) with "gentler" settings
            axis0.motor.config.current_lim = 10.0         # Slightly lower current for safety
            axis0.motor.config.current_lim_margin = 12.0  
            axis0.controller.config.vel_limit = 40.0      # Cap speed to prevent noise
            axis0.motor.config.pre_calibrated = True
            axis0.encoder.config.mode = ENCODER_MODE_INCREMENTAL
            axis0.encoder.config.cpr = 4000
            axis0.controller.config.control_mode = CONTROL_MODE_VELOCITY_CONTROL
            axis0.controller.config.input_mode = INPUT_MODE_VEL_RAMP
            axis0.controller.config.vel_ramp_rate = 15.0  # Smoother ramp
            
            # --- REDUCED GAINS FOR ABD/ADD (THE FIX) ---
            axis0.controller.config.vel_gain = 0.03            
            axis0.controller.config.vel_integrator_gain = 0.04 

            # 4. Global ODrive B (odrv1) Safety Settings
            self.odrv1.config.enable_brake_resistor = True
            self.odrv1.config.brake_resistance      = 2.0
            self.odrv1.config.max_regen_current     = 0.0
            
            print("Hardware tuned successfully (Axis 0 custom tuned).")

        except Exception as e:
            print(f"❌ Error configuring axes: {e}")

    def start(self, dof_index, session_type="Active", num_cycles=10, min_angle=-15.0, max_angle=15.0, all_limits=None):
        if self.running: return

        # Reset benchmark timing for every new session
        self.loop_benchmark_rows = []
        self._last_loop_perf_ns = None

        # ==================== NEW COMBINE FIX: STORE LIMITS ====================
        # Store the limits for hardware threads
        self.all_limits = all_limits if all_limits else {0: (-15.0, 15.0), 1: (-15.0, 15.0), 2: (-15.0, 15.0)}
        # =======================================================================

        # the master switchboard for my motors
        hw_mapping = {
            0: (self.odrv1, 1),  # DF/PF   -> Physically on odrv1, axis1
            1: (self.odrv0, 1),  # INV/EV  -> Stays the same
            2: (self.odrv0, 0)   # ABD/ADD -> Physically on odrv0, axis0
        }

        # Even for single-axis, we start ALL axes to 'lock' the stationary ones.
        # But we only assign the 'primary' movement to the one the user selected.
        indices_to_start = [0, 1, 2] 
        self.active_dof = dof_index # This stores which one should actually move
        self.active_axes_info = []

        for idx in indices_to_start:
            target_drive, target_axis_idx = hw_mapping.get(idx, (None, None))
            if target_drive is None: continue
            axis = target_drive.axis0 if target_axis_idx == 0 else target_drive.axis1
            #self._configure_axis(axis)
            self.active_axes_info.append({
                'axis': axis, 'dof_idx': idx, 'start_turns': 0.0, 'start_deg': 0.0
            })

        if not self.active_axes_info: return
        self.running = True

        amplitude = (max_angle - min_angle) / 2.0

        if session_type == "Passive" and dof_index == 3:
            print("Launching custom Passive Combine script (from ankle.py)...")
            # Removed 'amplitude' arg; the loop can read from self.all_limits dynamically
            self.thread = threading.Thread(target=self._passive_combine_control_loop, args=(num_cycles,), daemon=True)
        else:
            # Passes the custom asymmetric limits cleanly into the target thread loop
            self.thread = threading.Thread(target=self._control_loop, args=(num_cycles, min_angle, max_angle), daemon=True)
            
        self.thread.start()

    def _passive_combine_control_loop(self, num_cycles):
        print("Starting EXACT ankle1.py logic...")
        # 1. Grab the exact axes based on physical mapping
        ax0 = self.odrv1.axis1   # DF/PF physical motor
        ax1 = self.odrv0.axis1   # INV/EV physical motor
        ax2 = self.odrv0.axis0   # ABD/ADD physical motor

        GR0 = MOTOR_PARAMS[0]['gr']
        GR1 = MOTOR_PARAMS[1]['gr']
        GR2 = MOTOR_PARAMS[2]['gr']

        # 2. CRITICAL: Clear hardware errors so SERIAL_B is allowed to move!
        for ax in [ax0, ax1, ax2]:
            try: 
                ax.clear_errors()
                # Enforce velocity mode just in case
                ax.controller.config.control_mode = CONTROL_MODE_VELOCITY_CONTROL
                ax.controller.config.input_mode = INPUT_MODE_PASSTHROUGH
            except: 
                pass

        # 3. Enter Closed Loop (Identical to ankle1.py)
        try: ax0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
        except: pass
        try: ax1.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
        except: pass
        try: ax2.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
        except: pass
        
        time.sleep(0.3)
        self.start_time = time.time()

        # 4. Capture offsets
        try: pos0_offset = (ax0.encoder.pos_estimate / GR0) * 360.0
        except: pos0_offset = 0.0
        try: pos1_offset = (ax1.encoder.pos_estimate / GR1) * 360.0
        except: pos1_offset = 0.0
        try: pos2_offset = (ax2.encoder.pos_estimate / GR2) * 360.0
        except: pos2_offset = 0.0

        while self.running:

            loop_perf_ns = time.perf_counter_ns()

            if self._last_loop_perf_ns is not None:
                loop_period_ms = (
                    loop_perf_ns - self._last_loop_perf_ns
                ) / 1_000_000.0

                self.loop_benchmark_rows.append({
                    "loop_perf_ns": loop_perf_ns,
                    "loop_period_ms": loop_period_ms
                })

            self._last_loop_perf_ns = loop_perf_ns
            
            now = time.time()
            t = now - self.start_time

            # --- NEW: Initialize the message for the GUI ---
            msg = {"t": now, 
                   "angle_1": 0.0, "angle_2": 0.0, "angle_3": 0.0, 
                   "torque_1": 0.0, "torque_2": 0.0, "torque_3": 0.0,
                   "vel_1": 0.0, "vel_2": 0.0, "vel_3": 0.0,
                   "iq_1": 0.0, "iq_2": 0.0, "iq_3": 0.0}

            # --- CYCLE AUTO-STOP LOGIC ---
            total_duration = num_cycles * 5.0  # 5 seconds per cycle at 0.2Hz
            if t >= total_duration:
                print(f"Combine Session Complete: {num_cycles} cycles reached.")
                
                # CRITICAL FIX: Force motors to 0 velocity and IDLE before exiting
                for ax in [ax0, ax1, ax2]:
                    try:
                        ax.controller.input_vel = 0.0
                        ax.requested_state = 1  # AXIS_STATE_IDLE
                    except: 
                        pass
                        
                self.running = False
                self.emitter.session_finished.emit()
                break

            # Calculate proper bounds & targets for EACH axis using patient limits
            lim0 = self.all_limits[0]
            amp_0 = (lim0[1] - lim0[0]) / 2.0
            off_0 = (lim0[1] + lim0[0]) / 2.0
            ref_0 = off_0 + amp_0 * math.sin(2 * math.pi * 0.2 * t)

            lim1 = self.all_limits[1]
            amp_1 = (lim1[1] - lim1[0]) / 2.0
            off_1 = (lim1[1] + lim1[0]) / 2.0
            ref_1 = off_1 + amp_1 * math.sin(2 * math.pi * 0.2 * t)

            lim2 = self.all_limits[2]
            amp_2 = (lim2[1] - lim2[0]) / 2.0
            off_2 = (lim2[1] + lim2[0]) / 2.0
            ref_2 = off_2 + amp_2 * math.sin(2 * math.pi * 0.2 * t)

            msg["target_angle_1"] = ref_0   # DF/PF
            msg["target_angle_2"] = ref_1   # INV/EV
            msg["target_angle_3"] = ref_2   # ABD/ADD
            
            # Calculate specific Velocity Feedforward for each axis
            ff_vel_0 = amp_0 * (2 * math.pi * 0.2) * math.cos(2 * math.pi * 0.2 * t)
            ff_vel_1 = amp_1 * (2 * math.pi * 0.2) * math.cos(2 * math.pi * 0.2 * t)
            ff_vel_2 = amp_2 * (2 * math.pi * 0.2) * math.cos(2 * math.pi * 0.2 * t)

            # --- AXIS 0 (DF/PF) ---
            try:
                pos0 = (ax0.encoder.pos_estimate / GR0) * 360.0
                err0 = (pos0_offset + ref_0) - pos0
                ff0 = (ff_vel_0 / 360.0) * GR0
                vel0 = np.clip((self.kp_pos * (err0 / 360.0) * GR0) + ff0, -self.vel_limit, self.vel_limit) 
                ax0.controller.input_vel = float(vel0)
                
                # Save data to GUI
                iq0 = ax0.motor.current_control.Iq_measured
                # Use index 0 for PF/DF
                p0 = MOTOR_PARAMS[0]
                msg["torque_1"] = (float(iq0) * p0['kt'] * p0['gr'] * EFFICIENCY) if iq0 is not None else 0.0
                msg["vel_1"] = (ax0.encoder.vel_estimate / GR0) * 360.0
                msg["angle_1"] = pos0 - pos0_offset
                msg["iq_1"] = float(iq0) if iq0 is not None else 0.0
            except Exception as e:
                print(f"Error in Axis 0: {e}")

            # --- AXIS 1 (INV/EV) ---
            try:
                pos1 = (ax1.encoder.pos_estimate / GR1) * 360.0
                err1 = (pos1_offset + ref_1) - pos1
                ff1 = (ff_vel_1 / 360.0) * GR1
                vel1 = np.clip((self.kp_pos * (err1 / 360.0) * GR1) + ff1, -self.vel_limit, self.vel_limit)
                ax1.controller.input_vel = float(vel1)
                
                # Save data to GUI
                iq1 = ax1.motor.current_control.Iq_measured
                # Use index 1 for PF/DF
                p1 = MOTOR_PARAMS[1]
                msg["torque_2"] = (float(iq1) * p1['kt'] * p1['gr'] * EFFICIENCY) if iq1 is not None else 0.0
                msg["vel_2"] = (ax1.encoder.vel_estimate / GR1) * 360.0
                msg["angle_2"] = pos1 - pos1_offset
                msg["iq_2"] = float(iq1) if iq1 is not None else 0.0
            except Exception as e:
                print(f"Error in Axis 1: {e}")

            # --- AXIS 2 (ABD/ADD) ---
            try:
                pos2 = (ax2.encoder.pos_estimate / GR2) * 360.0
                err2 = (pos2_offset + ref_2) - pos2
                ff2 = (ff_vel_2 / 360.0) * GR2
                vel2 = np.clip((self.kp_pos * (err2 / 360.0) * GR2) + ff2, -self.vel_limit, self.vel_limit)
                ax2.controller.input_vel = float(vel2)
                
                # Save data to GUI
                iq2 = ax2.motor.current_control.Iq_measured
                # Use index 2 for PF/DF
                p2 = MOTOR_PARAMS[2]
                msg["torque_3"] = (float(iq2) * p2['kt'] * p2['gr'] * EFFICIENCY) if iq2 is not None else 0.0
                msg["vel_3"] = (ax2.encoder.vel_estimate / GR2) * 360.0
                msg["angle_3"] = pos2 - pos2_offset
                msg["iq_3"] = float(iq2) if iq2 is not None else 0.0
            except Exception as e:
                print(f"Error in Axis 2: {e}")

            msg["emit_perf_ns"] = time.perf_counter_ns()

            # --- SEND THE MESSAGE TO THE GUI ---
            if self.emitter:
                self.emitter.sample_received.emit(msg)
                
            time.sleep(0.01) 

    def stop(self):
        """Stops the thread and puts ALL motors into IDLE for safety."""
        self.running = False
        
        # Prevent thread from trying to kill itself (avoids RuntimeError)
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)
            self.thread = None
        
        # retry loops. Insist on setting motors to IDLE.
        if hasattr(self, 'active_axes_info'):
            for info in self.active_axes_info:
                for _ in range(5):  # Retry up to 5 times
                    try:
                        info['axis'].controller.input_vel = 0.0
                        info['axis'].requested_state = AXIS_STATE_IDLE
                        break  # Success! Break out of the retry loop
                    except: 
                        time.sleep(0.05) # Wait 50ms and try again

        # Extra Safety: Loop through all connected drives and IDLE them completely
        for odrv in [self.odrv0, self.odrv1]:
            if odrv:
                for ax in [odrv.axis0, odrv.axis1]:
                    for _ in range(5): # Retry up to 5 times
                        try:
                            ax.requested_state = AXIS_STATE_IDLE
                            break
                        except: 
                            time.sleep(0.05)
                            
        print("All motors stopped (IDLE).")

    def disconnect(self):
        """Releases the ODrive objects so other scripts can use the USB."""
        print("Releasing ODrive connections...")
        
        # 1. Stop motors for safety
        try:
            self.stop()
        except:
            pass

        # 2. Delete the objects explicitly
        if hasattr(self, 'odrv0'): del self.odrv0
        if hasattr(self, 'odrv1'): del self.odrv1
        if hasattr(self, 'axis'):  del self.axis
        
        self.odrv0 = None
        self.odrv1 = None
        self.axis = None

        # FORCE GARBAGE COLLECTION
        # This forces Python to release the USB handle immediately
        import gc
        gc.collect()
        
        # Wait for the OS to see the device is free
        print("Waiting for USB release...")
        time.sleep(3.0) 
        print("ODrives released.")

    def _control_loop(self, num_cycles, min_angle, max_angle):
        # --- Enter Closed Loop for ALL active axes ---
        for info in self.active_axes_info:
            axis = info['axis']
            try:
                # Use a "Silent Try" for clear_errors so it doesn't crash the setup
                try: 
                    axis.clear_errors() 
                except: 
                    pass 

                # Waking up the motor
                axis.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
                time.sleep(0.2)
                info['start_turns'] = axis.encoder.pos_estimate
                print(f"DOF {info['dof_idx']} is now ARMED.")
            except Exception as e:
                print(f"Could not enter closed loop for DOF {info['dof_idx']}: {e}")

        self.start_time = time.time()
        print(f"Active loop started. Active axes: {len(self.active_axes_info)}")

        # Reduce gain if running multiple motors to prevent jitter
        active_kp = self.kp_pos if len(self.active_axes_info) == 1 else (self.kp_pos * 0.35)
        
        while self.running:
            now = time.time()
            t_elapsed = now - self.start_time

            # --- CYCLE AUTO-STOP LOGIC ---
            total_duration = num_cycles * 5.0 
            if t_elapsed >= total_duration:
                print(f"Session Complete: {num_cycles} cycles reached.")
                
                # Robust retry loop to guarantee motors stop
                for info in self.active_axes_info:
                    for _ in range(5):  # Retry up to 5 times
                        try:
                            info['axis'].controller.input_vel = 0.0
                            info['axis'].requested_state = 1  # AXIS_STATE_IDLE
                            break  # Success! Break out of the retry loop
                        except: 
                            time.sleep(0.05)  # Wait 50ms and try again
                            
                self.running = False
                
                self.emitter.session_finished.emit()
                break
            
            msg = {"t": now, "angle_1": 0, "angle_2": 0, "angle_3": 0, 
                   "torque_1": 0, "torque_2": 0, "torque_3": 0,
                   "vel_1": 0.0, "vel_2": 0.0, "vel_3": 0.0,
                   "iq_1": 0.0, "iq_2": 0.0, "iq_3": 0.0}

            # Physics Constants for 0.2Hz Sine Wave
            freq = 0.2
            omega = 2 * math.pi * freq

            for info in self.active_axes_info:
                axis = info['axis']
                idx = info['dof_idx']
                gr = MOTOR_PARAMS[idx]['gr']
                kt = MOTOR_PARAMS[idx]['kt']

                try:
                    curr_turns = axis.encoder.pos_estimate
                    curr_deg = ((curr_turns - info['start_turns']) / gr) * 360.0 
                    iq = axis.motor.current_control.Iq_measured
                     # --- DYNAMIC TORQUE CALCULATION ---
                    params = MOTOR_PARAMS.get(idx, {'gr': gr, 'kt': 0.136}) # Fallback to generic if needed
                    torque_nm = (float(iq) * params['kt'] * params['gr'] * EFFICIENCY) if iq is not None else 0.0
                    curr_vel = (axis.encoder.vel_estimate / gr) * 360.0
                except: continue 

                if idx == self.active_dof:
                    # PRIMARY AXIS: Asymmetric scaling profile
                    angle_range = max_angle - min_angle
                    mid_point = (max_angle + min_angle) / 2.0

                    # Scales the safe trajectory directly within the patient's custom bounds
                    target_pos = mid_point + (angle_range / 2.0) * math.sin(omega * t_elapsed)
                    
                    # Derivative calculation for accurate velocity feedforward tracking
                    target_vel_deg = (angle_range / 2.0) * omega * math.cos(omega * t_elapsed)
                    
                    ff_vel = (target_vel_deg / 360.0) * gr
                    kp = self.kp_pos
                else:
                    # LOCKING AXIS: Hold at 0
                    target_pos = 0.0
                    ff_vel = 0.0
                    kp = self.kp_pos * 1.5 

                error = target_pos - curr_deg
                
                # Formula: (Proportional Correction) + (Velocity Boost)
                vel_cmd = (kp * (error / 360.0) * gr) + ff_vel
                vel_cmd = np.clip(vel_cmd, -self.vel_limit, self.vel_limit)
                
                try:
                    axis.controller.input_vel = float(vel_cmd)
                except: pass

                # Update the message for the GUI
                tag = f"_{idx+1}"
                msg[f"angle{tag}"] = curr_deg
                msg[f"torque{tag}"] = torque_nm
                msg[f"vel{tag}"] = curr_vel
                msg[f"iq{tag}"] = float(iq) if iq is not None else 0.0

            if self.emitter:
                self.emitter.sample_received.emit(msg)
            
            time.sleep(0.01)

# -------------------------
# Processor
# -------------------------
@dataclass
class RepMetrics:
    rep_no: int
    start_t: float
    end_t: float
    ROM: float
    peak_torque: float
    rmse: float
    duration: float
    # --- NEW CLINICAL MULTI-AXIS UPGRADES ---
    rom_all: list = None          # Stores [Axis0, Axis1, Axis2] individual ROMs
    peak_torque_all: list = None  # Stores [Axis0, Axis1, Axis2] individual Torques
    rmse_all: list = None         # Stores [Axis0, Axis1, Axis2] individual Accuracy scores

class DataEmitter(QObject):
    sample_received = pyqtSignal(dict)

    session_finished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)

class Processor:
    def __init__(self, sample_rate=200, buffer_seconds=20):
        self.sample_rate = sample_rate
        self.maxlen = int(sample_rate * buffer_seconds)
        self.t_buf = deque(maxlen=self.maxlen)
        self.angle_buf_1 = deque(maxlen=self.maxlen)
        self.angle_buf_2 = deque(maxlen=self.maxlen)
        self.angle_buf_3 = deque(maxlen=self.maxlen)

        self.torque_buf_1 = deque(maxlen=self.maxlen)
        self.torque_buf_2 = deque(maxlen=self.maxlen)
        self.torque_buf_3 = deque(maxlen=self.maxlen)
        self.torque_buf_3 = deque(maxlen=self.maxlen)
        
        self.vel_buf_1 = deque(maxlen=self.maxlen)
        self.vel_buf_2 = deque(maxlen=self.maxlen)
        self.vel_buf_3 = deque(maxlen=self.maxlen)
        
        self.iq_buf_1 = deque(maxlen=self.maxlen)
        self.iq_buf_2 = deque(maxlen=self.maxlen)
        self.iq_buf_3 = deque(maxlen=self.maxlen)
        self.session_rows = []
        self.rep_count = 0
        self.reps = []
        self._last_rep_t = -999
        self.min_rep_interval = 3.5
        self.angle_threshold = 8.0
        self.start_time = None
        self.fatigue = False
        self.baseline_peak = None
        self.active_dof = 0

    def push_sample(self, msg):
        t = msg.get("t", time.time())

        a1 = msg.get("angle_1", 0.0)
        a2 = msg.get("angle_2", 0.0)
        a3 = msg.get("angle_3", 0.0)

        t1 = msg.get("torque_1", 0.0)
        t2 = msg.get("torque_2", 0.0)
        t3 = msg.get("torque_3", 0.0)

        v1 = msg.get("vel_1", 0.0)
        v2 = msg.get("vel_2", 0.0)
        v3 = msg.get("vel_3", 0.0)

        iq1 = msg.get("iq_1", 0.0)
        iq2 = msg.get("iq_2", 0.0)
        iq3 = msg.get("iq_3", 0.0)

        target1 = msg.get("target_angle_1", np.nan)
        target2 = msg.get("target_angle_2", np.nan)
        target3 = msg.get("target_angle_3", np.nan)

        self.angle_buf_1.append(a1)
        self.angle_buf_2.append(a2)
        self.angle_buf_3.append(a3)

        self.torque_buf_1.append(t1)
        self.torque_buf_2.append(t2)
        self.torque_buf_3.append(t3)

        self.vel_buf_1.append(v1)
        self.vel_buf_2.append(v2)
        self.vel_buf_3.append(v3)

        self.iq_buf_1.append(iq1)
        self.iq_buf_2.append(iq2)
        self.iq_buf_3.append(iq3)

        if self.start_time is None:
            self.start_time = t

        self.t_buf.append(t)
        self.session_rows.append({
            "t": t,
            "angle_1": a1,
            "angle_2": a2,
            "angle_3": a3,
            "torque_1": t1,
            "torque_2": t2,
            "torque_3": t3,
            "vel_1": v1,
            "vel_2": v2,
            "vel_3": v3,
            "iq_1": iq1,
            "iq_2": iq2,
            "iq_3": iq3,

            "target_angle_1": target1,
            "target_angle_2": target2,
            "target_angle_3": target3
        })

        self._try_detect_rep(t)

    def _try_detect_rep(self, t):
        angle_bufs = [self.angle_buf_1, self.angle_buf_2, self.angle_buf_3]
        torque_bufs = [self.torque_buf_1, self.torque_buf_2, self.torque_buf_3]
        
        # Use DF/PF (0) as the reference pacemaker for cycle timing if in Combine mode (3)
        idx = self.active_dof if self.active_dof < 3 else 0
        angle_buf = angle_bufs[idx]
        torque_buf = torque_bufs[idx]

        # Need at least 3 points to compute velocity
        if len(angle_buf) < 3:
            return

        # Compute time differences
        dt = np.diff(self.t_buf)[-2:]
        if len(dt) < 2 or np.any(dt == 0):
            return

        # Angular velocity
        velocity = np.diff(angle_buf)[-2:] / dt

        # Detect peak: velocity changes from + to -
        if velocity[-2] > 0 and velocity[-1] <= 0:
            if (t - self._last_rep_t) >= self.min_rep_interval:
                self.rep_count += 1
                self._last_rep_t = t

                # Window for rep metrics
                window = 1.6
                cutoff = t - window

                times = [tt for tt in self.t_buf if tt >= cutoff]
                if not times:
                    return

                duration = times[-1] - times[0] if len(times) > 1 else 0.0
                freq = 0.2 
                
                # Dynamic multi-axis vector evaluation
                rom_all = []
                peak_torque_all = []
                rmse_all = []
                
                amp_attr = getattr(self, 'target_amplitude', 15.0)
                off_attr = getattr(self, 'target_offset', 0.0)

                for i in range(3):
                    angles_i = [a for tt, a in zip(self.t_buf, angle_bufs[i]) if tt >= cutoff]
                    torques_i = [q for tt, q in zip(self.t_buf, torque_bufs[i]) if tt >= cutoff]
                    
                    r_i = max(angles_i) - min(angles_i) if angles_i else 0.0
                    p_i = max(torques_i) if torques_i else 0.0
                    
                    # Extract correct target amplitude and offset profile per axis
                    if isinstance(amp_attr, list):
                        amp_i = amp_attr[i]
                        off_i = off_attr[i]
                    else:
                        amp_i = amp_attr if self.active_dof == i else 0.0
                        off_i = off_attr if self.active_dof == i else 0.0

                    target_i = [
                        off_i + (amp_i * math.sin(2 * math.pi * freq * (tt - self.start_time)))
                        for tt in times
                    ]
                    
                    rmse_i = float(np.sqrt(np.mean((np.array(angles_i) - np.array(target_i)) ** 2))) if angles_i and target_i else 0.0
                    
                    rom_all.append(r_i)
                    peak_torque_all.append(p_i)
                    rmse_all.append(rmse_i)

                # Assign scalars to maintain legacy support for standard single-axis workflows
                ROM = rom_all[idx]
                peak_torque = peak_torque_all[idx]
                rmse = rmse_all[idx]

                rep = RepMetrics(
                    self.rep_count, times[0], times[-1], ROM, peak_torque, rmse, duration,
                    rom_all=rom_all, peak_torque_all=peak_torque_all, rmse_all=rmse_all
                )
                self.reps.append(rep)

                # Fatigue detection evaluated on the designated active workspace baseline
                """
                primary_peak = peak_torque_all[0] if self.active_dof == 3 else peak_torque_all[self.active_dof]
                if self.baseline_peak is None:
                    valid_pushes = [r.peak_torque_all[0] if r.peak_torque_all else r.peak_torque for r in self.reps if (r.peak_torque_all[0] if r.peak_torque_all else r.peak_torque) > 1.0]
                    if len(valid_pushes) >= 3:
                        self.baseline_peak = float(np.mean(valid_pushes[:3]))

                if self.baseline_peak and primary_peak < 0.8 * self.baseline_peak:
                    self.fatigue = True """

    def get_live_series(self):
        return (
          list(self.t_buf),
          (list(self.angle_buf_1), list(self.angle_buf_2), list(self.angle_buf_3)),
          (list(self.torque_buf_1), list(self.torque_buf_2), list(self.torque_buf_3)),
          (list(self.vel_buf_1), list(self.vel_buf_2), list(self.vel_buf_3))
        )
        #return list(self.t_buf), list(self.angle_buf), list(self.torque_buf), list(self.emg_buf)

    def get_summary(self):
        angle_bufs = [
            self.angle_buf_1,
            self.angle_buf_2,
            self.angle_buf_3
        ]
        torque_bufs = [
            self.torque_buf_1,
            self.torque_buf_2,
            self.torque_buf_3
        ]
        vel_bufs = [
            self.vel_buf_1,
            self.vel_buf_2,
            self.vel_buf_3
        ]
        iq_bufs = [
            self.iq_buf_1,
            self.iq_buf_2,
            self.iq_buf_3
        ]

        # Prevent IndexError during Combine Mode (Index 3)
        safe_idx = 0 if self.active_dof == 3 else self.active_dof

        buf = angle_bufs[safe_idx]
        tbuf = torque_bufs[safe_idx]
        vbuf = vel_bufs[safe_idx]
        iqbuf = iq_bufs[safe_idx]

        ROM = (max(buf) - min(buf)) if buf else 0.0
        peak_torque = max(tbuf) if tbuf else 0.0

        # Peak absolute velocity and Iq
        peak_vel = max([abs(v) for v in vbuf]) if vbuf else 0.0
        peak_iq = max([abs(i) for i in iqbuf]) if iqbuf else 0.0

        reps = self.rep_count
        last_rmse = self.reps[-1].rmse if self.reps else 0.0
        time_on_task = (self.t_buf[-1] - self.start_time) if self.start_time and len(self.t_buf) else 0.0
        return {"ROM": ROM, "peak_torque": peak_torque, "peak_vel": round(peak_vel, 2), "peak_iq": round(peak_iq, 2),"reps": reps, "rmse": last_rmse, "time_on_task": time_on_task, "fatigue": self.fatigue}

    def export_csv(self, path):
        df = pd.DataFrame(self.session_rows)
        df.to_csv(path, index=False)
        return path

    def generate_pdf(self, path, patient):
        if not HAVE_REPORTLAB:
            raise RuntimeError("reportlab not installed")
        c = pdf_canvas.Canvas(path, pagesize=letter)
        c.setFont("Helvetica", 12)
        c.drawString(40, 750, f"Patient: {patient.get('name','-')}  ID: {patient.get('id','-')}")
        c.drawString(40, 735, f"Notes: {patient.get('notes','')}")
        cards = self.get_summary()
        y = 700
        for k,v in cards.items():
            c.drawString(40, y, f"{k}: {v}")
            y -= 16
        c.showPage(); c.save()
        return path

# -------------------------
# PyQt GUI Application
# -------------------------
class HCIWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ankle Rehab Control System")
        self.resize(1280, 850)
        self.setStyleSheet(DARK_THEME_STYLE) # This turns the background dark

        self.gui_log_stream = LogStream()
        self.gui_log_stream.text_written.connect(self.append_to_log)
        sys.stdout = TeeStream(sys.stdout, self.gui_log_stream)
        sys.stderr = TeeStream(sys.stderr, self.gui_log_stream)

        self.comm = ODriveManager()
        self.processor = Processor(sample_rate=200)
        self.history_manager = HistoryManager()

        self.gui_benchmark_rows = []
        self.telemetry_benchmark_rows = []

        self._last_gui_perf_ns = None
        self._benchmark_saved = False

        self.emitter = DataEmitter(self)
        self.emitter.sample_received.connect(self.handle_sample)
        self.comm.register_callback(self.emitter)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_ui)
        self.timer.setInterval(120)
        self.running = False
        self._build_ui()

        self.start_btn.setObjectName("start_btn") # Makes Start button Green
        self.stop_btn.setObjectName("stop_btn")   # Makes Stop button Red

        result = self.comm.connect()

        if result == 0:
            self.conn_label.setText("Robot: Connected (2x ODrive)")
            self.conn_label.setStyleSheet("color: green; font-weight: bold;")
            self.start_btn.setEnabled(True)

        elif result == 1:
            self.conn_label.setText("Error: No ODrives detected")
            self.conn_label.setStyleSheet("color: red; font-weight: bold;")
            self.start_btn.setEnabled(False)

        elif result == 2:
            self.conn_label.setText("Error: ODrive A not found")
            self.conn_label.setStyleSheet("color: red; font-weight: bold;")
            self.start_btn.setEnabled(False)

        elif result == 3:
            self.conn_label.setText("Error: ODrive B not found")
            self.conn_label.setStyleSheet("color: red; font-weight: bold;")
            self.start_btn.setEnabled(False)

    def handle_sample(self, msg):
        """
        Receives telemetry emitted by the hardware-control thread.
        Measures software transfer latency before forwarding the
        sample to the normal Processor.
        """

        receive_perf_ns = time.perf_counter_ns()

        emit_perf_ns = msg.get("emit_perf_ns", None)

        if emit_perf_ns is not None:
            latency_ms = (
                receive_perf_ns - emit_perf_ns
            ) / 1_000_000.0

            self.telemetry_benchmark_rows.append({
                "emit_perf_ns": emit_perf_ns,
                "receive_perf_ns": receive_perf_ns,
               "control_to_gui_latency_ms": latency_ms
            })

        # Continue the ORIGINAL processing path
        self.processor.push_sample(msg)

    def _build_ui(self):
        # MAIN LAYOUT (Horizontal: Left Controls, Right Graphs)
        layout_main = QHBoxLayout(self)
        
        # --- LEFT COLUMN (CONTROLS) ---
        col_left = QVBoxLayout()
        col_left.setContentsMargins(10, 10, 10, 10)
        
        # Connection Header
        self.conn_label = QLabel("Robot: Disconnected")
        self.conn_label.setStyleSheet("font-weight: bold; color: #8b949e;")
        col_left.addWidget(self.conn_label)

        # Session Box (Inputs)
        box_session = QGroupBox("Session")
        form = QFormLayout()
        self.patient_name = QLineEdit("Test Patient")
        self.patient_id = QLineEdit("ID-001")
        self.session_type = QComboBox(); self.session_type.addItems(["Passive","Active"])
        form.addRow("Patient:", self.patient_name)
        form.addRow("ID:", self.patient_id)
        form.addRow("Type:", self.session_type)
        box_session.setLayout(form)
        col_left.addWidget(box_session)

        # Movement Box (DOF)
        box_dof = QGroupBox("Motors / DOF")
        vbox_dof = QVBoxLayout()
        self.rb_df_pf = QRadioButton("Dorsiflexion / Plantarflexion")
        self.rb_inv_ev = QRadioButton("Inversion / Eversion")
        self.rb_abd_add = QRadioButton("Abduction / Adduction")
        self.rb_combine = QRadioButton("Combine (All DOFs)")
        self.rb_df_pf.setChecked(True)
        for rb in [self.rb_df_pf, self.rb_inv_ev, self.rb_abd_add, self.rb_combine]:
            vbox_dof.addWidget(rb)
        
        # Amplitude/Cycles inside DOF box
        # ROM Measurement Wizard Trigger
        self.rom_wizard_btn = QPushButton(" Measure Patient ROM")
        self.rom_wizard_btn.setStyleSheet("background-color: #5c6bc0; color: white; font-weight: bold;")
        self.rom_wizard_btn.clicked.connect(self.start_rom_assessment)
        vbox_dof.addWidget(self.rom_wizard_btn)

        # --- Axis 0: DF/PF ---
        self.min_angle_spb_0 = QSpinBox(); self.min_angle_spb_0.setRange(-60, 0); self.min_angle_spb_0.setValue(-15)
        self.max_angle_spb_0 = QSpinBox(); self.max_angle_spb_0.setRange(0, 60); self.max_angle_spb_0.setValue(15)
        vbox_dof.addWidget(QLabel("DF/PF Safe Min/Max (°):"))
        h_box_0 = QHBoxLayout()
        h_box_0.addWidget(self.min_angle_spb_0); h_box_0.addWidget(self.max_angle_spb_0)
        vbox_dof.addLayout(h_box_0)

        # --- Axis 1: INV/EV ---
        self.min_angle_spb_1 = QSpinBox(); self.min_angle_spb_1.setRange(-60, 0); self.min_angle_spb_1.setValue(-15)
        self.max_angle_spb_1 = QSpinBox(); self.max_angle_spb_1.setRange(0, 60); self.max_angle_spb_1.setValue(15)
        vbox_dof.addWidget(QLabel("INV/EV Safe Min/Max (°):"))
        h_box_1 = QHBoxLayout()
        h_box_1.addWidget(self.min_angle_spb_1); h_box_1.addWidget(self.max_angle_spb_1)
        vbox_dof.addLayout(h_box_1)

        # --- Axis 2: ABD/ADD ---
        self.min_angle_spb_2 = QSpinBox(); self.min_angle_spb_2.setRange(-60, 0); self.min_angle_spb_2.setValue(-15)
        self.max_angle_spb_2 = QSpinBox(); self.max_angle_spb_2.setRange(0, 60); self.max_angle_spb_2.setValue(15)
        vbox_dof.addWidget(QLabel("ABD/ADD Safe Min/Max (°):"))
        h_box_2 = QHBoxLayout()
        h_box_2.addWidget(self.min_angle_spb_2); h_box_2.addWidget(self.max_angle_spb_2)
        vbox_dof.addLayout(h_box_2)

        # Re-add number of cycles inputs below bounds
        self.num_cycles = QSpinBox(); self.num_cycles.setRange(1,1000); self.num_cycles.setValue(10)
        vbox_dof.addWidget(QLabel("Number of Cycles:"))
        vbox_dof.addWidget(self.num_cycles)
        
        box_dof.setLayout(vbox_dof)
        col_left.addWidget(box_dof)

        # Action Buttons
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("START")
        self.stop_btn = QPushButton("STOP / IDLE")
        self.start_btn.clicked.connect(self.start_session)
        self.stop_btn.clicked.connect(self.stop_session)
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)
        col_left.addLayout(btn_layout)

        # Event Log (Modular bottom)
        self.box_log = QGroupBox("Event Log")
        self.box_log.setObjectName("EventLogBox")
        
        # Set a maximum height to force it to be shorter (e.g., 250 pixels)
        self.box_log.setMaximumHeight(400) 
        
        log_layout = QVBoxLayout()
        log_layout.setContentsMargins(5, 5, 5, 5)
        log_layout.setSpacing(2) 
        
        self.report_log = QTextEdit()
        self.report_log.setReadOnly(True)
        log_layout.addWidget(self.report_log)
        
        self.box_log.setLayout(log_layout)
        
        # 2. REMOVE the stretch=1 argument so it doesn't try to fill the screen
        col_left.addWidget(self.box_log)

        # --- SESSION REPORT BOX ---
        self.box_report = QGroupBox("Session Report")
        report_layout = QVBoxLayout()
        report_layout.setContentsMargins(5, 5, 5, 5)
        
        self.text_session_report = QTextEdit()
        self.text_session_report.setReadOnly(True)
        self.text_session_report.setPlaceholderText("End of session summary will appear here...")
        
        report_layout.addWidget(self.text_session_report)
        self.box_report.setLayout(report_layout)
        
        # Adding stretch=1 HERE makes the report box act as the spring!
        col_left.addWidget(self.box_report, stretch=1)
        
        # --- CALIBRATION BUTTON ---
        self.calib_btn = QPushButton("Calibration Wizard")
        self.calib_btn.clicked.connect(self.calibration_wizard)
        self.calib_btn.setMinimumHeight(40)  # Make it slightly taller so it stands out
        self.calib_btn.setStyleSheet("background-color: #3b82f6; color: white; font-weight: bold;")
        
        # Add it to the column FIRST (so it sits on top)
        col_left.addWidget(self.calib_btn)

        # --- EXPORT BUTTONS ---
        layout_exports = QHBoxLayout()
        
        self.btn_export_pdf = QPushButton("Export PDF")
        self.btn_export_pdf.setMinimumHeight(35)
        self.btn_export_pdf.clicked.connect(self.export_pdf)
        
        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_csv.setMinimumHeight(35)
        self.btn_export_csv.clicked.connect(self.export_csv)
        
        layout_exports.addWidget(self.btn_export_pdf)
        layout_exports.addWidget(self.btn_export_csv)
        
        # Add the horizontal export layout SECOND (so it sits on the bottom)
        col_left.addLayout(layout_exports)

        # --- RIGHT COLUMN (TELEMETRY) ---
        col_right = QVBoxLayout()
        
        # Setup Graphs
        pg.setConfigOption('background', '#0d1117') 
        pg.setConfigOption('foreground', '#8b949e') 
        self.plot_widget = pg.GraphicsLayoutWidget()
        col_right.addWidget(self.plot_widget, stretch=4)
        
        # Modular Data Cards at the bottom of graphs
        cards_layout = QHBoxLayout()
        self.card_rom = QLabel("ROM: -")
        self.card_peak = QLabel("Peak T: -")
        self.card_reps = QLabel("Reps: 0")
        self.card_rmse = QLabel("RMSE: -")
        self.card_time = QLabel("Time: 0.0s")
        self.card_fatigue = QLabel("Fatigue: -")
        
        for c in (self.card_rom, self.card_peak, self.card_reps, self.card_rmse, self.card_time, self.card_fatigue):
            c.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; padding: 10px; border-radius: 4px; color: #58a6ff; font-weight: bold;")
            cards_layout.addWidget(c)
        
        col_right.addLayout(cards_layout)

        # Add columns to main layout
        layout_main.addLayout(col_left, stretch=1)
        layout_main.addLayout(col_right, stretch=3)

        # Re-initialize the curves (usually done in tab_live)
        self._init_curves()
        
    def _init_curves(self):
        self.angle_curves = []
        self.target_curves = []
        self.torque_curves = []
        self.vel_curves = []
        self.all_plots = []
        headers = ["DOF 1: DF/PF", "DOF 2: INV/EV", "DOF 3: ABD/ADD"]

        for col in range(3):
            p_a = self.plot_widget.addPlot(row=0, col=col, title=f"Angle - {headers[col]}")
            p_a.showGrid(x=True, y=True, alpha=0.1)
            self.target_curves.append(p_a.plot(pen=pg.mkPen(color='#b81116', style=Qt.DashLine)))
            self.angle_curves.append(p_a.plot(pen=pg.mkPen(color='#00ffff', width=2))) # Neon Cyan
            self.all_plots.append(p_a)

            p_t = self.plot_widget.addPlot(row=1, col=col, title=f"Torque")
            p_t.showGrid(x=True, y=True, alpha=0.1)
            self.torque_curves.append(p_t.plot(pen=pg.mkPen(color='#ff00ff', width=2))) # Neon Pink
            self.all_plots.append(p_t)

            p_v = self.plot_widget.addPlot(row=2, col=col, title=f"Velocity")
            p_v.showGrid(x=True, y=True, alpha=0.1)
            self.vel_curves.append(p_v.plot(pen=pg.mkPen(color='#00ff00', width=2)))    # Neon Green
            self.all_plots.append(p_v)

        for i in range(1, len(self.all_plots)):
            self.all_plots[i].setXLink(self.all_plots[0])

    def tab_input(self):
        w = QWidget(); v = QVBoxLayout()
        form = QFormLayout()
        self.patient_name = QLineEdit("Test Patient")
        form.addRow("Patient name:", self.patient_name)
        self.patient_id = QLineEdit("ID-001")
        form.addRow("Patient ID:", self.patient_id)
        self.session_type = QComboBox(); self.session_type.addItems(["Active","Passive","Perturbation"])
        form.addRow("Session type:", self.session_type)
        #self.control_mode = QComboBox(); self.control_mode.addItems(["isometric","isotonic","isokinetic","CPM"])
        #form.addRow("Control mode:", self.control_mode)
        # -------------------------
        # DOF Selection (Radio Buttons)
        # -------------------------
        self.dof_group = QGroupBox("Ankle Degree of Freedom")
        dof_layout = QVBoxLayout()

        self.rb_df_pf = QRadioButton("Dorsiflexion / Plantarflexion")
        self.rb_inv_ev = QRadioButton("Inversion / Eversion")
        self.rb_abd_add = QRadioButton("Abduction / Adduction")
        self.rb_combine = QRadioButton("Combine (All DOFs)")

        # Default DOF
        self.rb_df_pf.setChecked(True)

        dof_layout.addWidget(self.rb_df_pf)
        dof_layout.addWidget(self.rb_inv_ev)
        dof_layout.addWidget(self.rb_abd_add)
        dof_layout.addWidget(self.rb_combine)

        self.dof_group.setLayout(dof_layout)
        form.addRow(self.dof_group)
        self.amplitude_spb = QSpinBox()
        self.amplitude_spb.setRange(1, 35)  # Limits movement to safe rehab range
        self.amplitude_spb.setValue(15)     # Default 15 degrees
        self.amplitude_spb.setSuffix(" deg")
        form.addRow("Target Amplitude:", self.amplitude_spb)
        self.num_cycles = QSpinBox(); self.num_cycles.setRange(1,1000); self.num_cycles.setValue(30)
        form.addRow("Number of cycles:", self.num_cycles)
        self.notes = QTextEdit()
        form.addRow("Notes:", self.notes)
        v.addLayout(form)
        btns = QHBoxLayout()
        self.calib_btn = QPushButton("Calibration Wizard")
        self.calib_btn.clicked.connect(self.calibration_wizard)
        btns.addWidget(self.calib_btn)
        v.addLayout(btns)
        w.setLayout(v)
        return w

    # DOF HELPER FUNCTIONS
    def get_selected_dof(self):
        if self.rb_df_pf.isChecked():
            return "DF_PF"
        elif self.rb_inv_ev.isChecked():
            return "INV_EV"
        elif self.rb_abd_add.isChecked():
            return "ABD_ADD"
        elif self.rb_combine.isChecked():
            return "COMBINE"

    def get_dof_index(self):
        return {
            "DF_PF": 0,
            "INV_EV": 1,
            "ABD_ADD": 2,
            "COMBINE":3
        }[self.get_selected_dof()]

    # INPUT PANEL LOCK / UNLOCK
    def set_input_panel_enabled(self, enabled: bool):
        """Disables/Enables input fields during a running session."""
        widgets = [
            self.patient_id, self.patient_name, self.session_type,
            self.rb_df_pf, self.rb_inv_ev, self.rb_abd_add, self.rb_combine,
            self.rom_wizard_btn,
            self.min_angle_spb_0, self.max_angle_spb_0,
            self.min_angle_spb_1, self.max_angle_spb_1,
            self.min_angle_spb_2, self.max_angle_spb_2,
            self.num_cycles, self.calib_btn,
            self.btn_export_pdf, self.btn_export_csv
        ]

        for w in widgets:
            if hasattr(self, w.__class__.__name__): # Safety check
                 w.setEnabled(enabled)
            elif w is not None:
                 w.setEnabled(enabled)
    # START / STOP BUTTON STATE
    def update_session_buttons(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def tab_live(self):
        w = QWidget(); v = QVBoxLayout()
        # Make the graph area match the dark theme
        pg.setConfigOption('background', '#0d1117') 
        pg.setConfigOption('foreground', '#8b949e') 
        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setStyleSheet("border: 1px solid #30363d; border-radius: 8px;")

        self.angle_curves = []
        self.target_curves = []
        self.torque_curves = []
        self.vel_curves = []

        headers = ["DOF 1: DF/PF", "DOF 2: INV/EV", "DOF 3: ABD/ADD"]

        # Build a 3x3 Grid
        for col in range(3):
            # Row 0: Angle
            p_a = self.plot_widget.addPlot(row=0, col=col, title=f"Angle - {headers[col]} (deg)")
            p_a.showGrid(x=True, y=True)
            p_a.setLabel('left', "Angle", units='deg')
            p_a.setLabel('bottom', "Time", units='s')

            # THE NEW NEON STYLE:
            self.target_curves.append(p_a.plot(pen=pg.mkPen(color='#444444', style=Qt.DashLine)))
            self.angle_curves.append(p_a.plot(pen=pg.mkPen(color='#00ffff', width=2))) # Neon Cyan
            self.all_plots.append(p_a)

            p_t = self.plot_widget.addPlot(row=1, col=col, title=f"Torque - {headers[col]} (Nm)")
            p_t.showGrid(x=True, y=True)
            p_t.setLabel('left', "Torque", units='Nm')
            p_t.setLabel('bottom', "Time", units='s')
            self.torque_curves.append(p_t.plot(pen=pg.mkPen(color='#ff00ff', width=2))) # Neon Pink
            self.all_plots.append(p_t)

            p_v = self.plot_widget.addPlot(row=2, col=col, title=f"Velocity - {headers[col]} (deg/s)")
            p_v.showGrid(x=True, y=True)
            p_v.setLabel('left', "Velocity", units='deg/s')
            p_v.setLabel('bottom', "Time", units='s')
            self.vel_curves.append(p_v.plot(pen=pg.mkPen(color='#00ff00', width=2)))    # Neon Green
            self.all_plots.append(p_v)
            
        # Link all X-axes so if one scrolls, they all scroll together
        for i in range(1, len(self.all_plots)):
            self.all_plots[i].setXLink(self.all_plots[0])
            
        v.addWidget(self.plot_widget)

        # --- INFO CARDS ---
        cards = QHBoxLayout()
        self.card_rom = QLabel("ROM: -")
        self.card_peak = QLabel("Peak T: -")
        self.card_reps = QLabel("Reps: 0")
        self.card_rmse = QLabel("RMSE: -")
        self.card_time = QLabel("Time on task: 0.0s")
        self.card_fatigue = QLabel("Fatigue: NORMAL") # <-- ADDED FATIGUE CARD

        # THE NEW MODULE STYLE:
        for c in (self.card_rom, self.card_peak, self.card_reps, self.card_rmse, self.card_time, self.card_fatigue):
            c.setFixedWidth(200)
            c.setStyleSheet("""
                background-color: #161b22; 
                border: 1px solid #30363d; 
                border-radius: 6px; 
                padding: 10px; 
                font-weight: bold; 
                color: #58a6ff;
            """)
            cards.addWidget(c)
        
        v.addLayout(cards)
        w.setLayout(v)
        return w
    
    def update_ui(self):

        if self.running:
            gui_perf_ns = time.perf_counter_ns()

            if self._last_gui_perf_ns is not None:
                gui_interval_ms = (
                    gui_perf_ns - self._last_gui_perf_ns
                ) / 1_000_000.0

                self.gui_benchmark_rows.append({
                    "gui_perf_ns": gui_perf_ns,
                    "gui_interval_ms": gui_interval_ms
                })

            self._last_gui_perf_ns = gui_perf_ns
        
        t, angles, torques, vels = self.processor.get_live_series()
        if not t or self.processor.start_time is None: return

        # Calculate time relative to session start
        xs = np.array(t) - self.processor.start_time
        
        # RIGHT-TO-LEFT SCROLLING LOGIC
        window_size = 10.0 # Show the last 10 seconds
        now = xs[-1]
        
        xmin = now - window_size
        xmax = now
        
        # Update the curves
        idx = self.processor.active_dof
        for i in range(3):
            # Optimized: Convert to numpy once
            curr_xs = xs
            self.angle_curves[i].setData(curr_xs, np.array(angles[i]))
            self.torque_curves[i].setData(curr_xs, np.array(torques[i]))
            self.vel_curves[i].setData(curr_xs, np.array(vels[i]))

            if (idx == 3 or idx == i):
                freq = 0.2
                # Extract the specific axis target if Combine mode (list), else use scalar
                amp_attr = getattr(self.processor, 'target_amplitude', 15.0)
                off_attr = getattr(self.processor, 'target_offset', 0.0)
                
                current_amp = amp_attr[i] if isinstance(amp_attr, list) else amp_attr
                current_offset = off_attr[i] if isinstance(off_attr, list) else off_attr

                # Align visual tracking curves perfectly with the individual offset midpoint shift
                target_y = current_offset + current_amp * np.sin(2 * np.pi * freq * curr_xs)
                self.target_curves[i].setData(curr_xs, target_y)
            else:
                self.target_curves[i].setData([], [])

        # APPLY THE SCROLL
        # set it on the first plot; others follow due to setXLink
        if len(self.all_plots) > 0:
            self.all_plots[0].setXRange(xmin, xmax, padding=0)

        # Update the Summary Labels
        s = self.processor.get_summary()
        self.card_rom.setText(f"ROM: {s['ROM']:.2f} deg")
        self.card_peak.setText(f"Peak T: {s['peak_torque']:.2f} Nm")
        self.card_reps.setText(f"Reps: {s['reps']}")
        self.card_rmse.setText(f"RMSE: {s['rmse']:.2f}")
        self.card_time.setText(f"Time: {s['time_on_task']:.1f}s")

        # --- NEW FATIGUE LOGIC ---
        if s.get('fatigue', False):
            self.card_fatigue.setText("Fatigue: DETECTED!")
            self.card_fatigue.setStyleSheet("font-size:14px; padding:6px; border: 2px solid red; color: red; font-weight: bold;")
        else:
            self.card_fatigue.setText("Fatigue: NORMAL")
            self.card_fatigue.setStyleSheet("font-size:14px; padding:6px; border: 1px solid #ddd; color: black;")
            
    def append_to_log(self, text):
        """Safely updates the GUI and keeps the scroll at the bottom."""
        self.report_log.moveCursor(QTextCursor.End)
        self.report_log.insertPlainText(text)
        self.report_log.ensureCursorVisible()

    def tab_reports(self):
        w = QWidget(); v = QVBoxLayout()
        self.report_log = QTextEdit(); self.report_log.setReadOnly(True)
        v.addWidget(self.report_log)
        btns = QHBoxLayout()
        self.export_csv_btn = QPushButton("Export CSV")
        self.export_csv_btn.clicked.connect(self.export_csv)
        btns.addWidget(self.export_csv_btn)
        self.export_pdf_btn = QPushButton("Export PDF")
        self.export_pdf_btn.clicked.connect(self.export_pdf)
        btns.addWidget(self.export_pdf_btn)
        v.addLayout(btns)
        w.setLayout(v)
        return w

    def calibration_wizard(self):
        """
        Runs the external calibration script inside the current process 
        to avoid USB resource contention.
        """
        if self.running:
            self.report_log.append("⚠️ STOP SESSION before calibrating.")
            return

        CALIBRATION_SCRIPT_PATH = "/home/bright/Downloads/calibration.py"

        if not os.path.exists(CALIBRATION_SCRIPT_PATH):
            self.report_log.append(f"❌ Script not found: {CALIBRATION_SCRIPT_PATH}")
            return

        self.report_log.append("--- Starting Calibration Wizard ---")
        self.conn_label.setText("Status: Calibrating (Please Wait)...")
        self.conn_label.setStyleSheet("color: orange; font-weight: bold;")
        
        # Disconnect our handles to be safe
        self.report_log.append("Releasing internal ODrive handles...")
        self.comm.disconnect()
        
        # Force UI update so the user sees the message before the freeze
        QApplication.processEvents() 

        # Run the external script using exec()
        # This runs the code in THIS process, avoiding the USB lock error.
        self.report_log.append("Executing calibration logic...")
        
        try:
            # Read the external file
            with open(CALIBRATION_SCRIPT_PATH, 'r') as f:
                script_content = f.read()
            
            # Create a sandboxed namespace so it doesn't mess up GUI variables
            calibration_scope = {
                "__name__": "__main__",  # Triggers 'if __name__ == "__main__":' blocks
                "__file__": CALIBRATION_SCRIPT_PATH,
                # Pass common libraries if needed, or let it import them
            }
            
            # EXECUTE THE SCRIPT
            exec(script_content, calibration_scope)
            
            self.report_log.append("Calibration completed successfully.")

        except SystemExit:
            # If calibration.py calls sys.exit(), catch it so GUI doesn't close
            self.report_log.append("ℹ️ Calibration script finished.")
            
        except Exception as e:
            self.report_log.append(f"❌ Calibration Error: {e}")
            import traceback
            traceback.print_exc()

        # Reconnect automatically
        self.report_log.append("Reconnecting to hardware...")
        QApplication.processEvents()
        
        result = self.comm.connect()
        if result == 0:
            self.conn_label.setText("Robot: Connected (2x ODrive)")
            self.conn_label.setStyleSheet("color: green; font-weight: bold;")
            self.start_btn.setEnabled(True)
            self.report_log.append("Ready for therapy.")
        else:
            self.conn_label.setText("Error: Reconnect Failed")
            self.conn_label.setStyleSheet("color: red; font-weight: bold;")
            self.report_log.append("❌ Failed to reconnect. Please Unplug/Replug USB.")

    def start_rom_assessment(self):
        """Placeholder stub for executing the patient Range of Motion calculation wizard."""
        self.report_log.append("--- Starting Range of Motion Assessment ---")
        self.report_log.append("⚠️ ROM wizard logic not yet finalized.")

    def start_session(self):
        if self.comm.running: return  # Guard against starting multiple concurrent sessions
        session_type = self.session_type.currentText()
        if session_type != "Passive":
            print(f"⚠️ '{session_type}' mode is not yet implemented! Please select 'Passive'.")
            return
            
        if not (self.comm.odrv0 and self.comm.odrv1):
            self.conn_label.setText("Error: ODrive Not Connected")
            self.conn_label.setStyleSheet("color: red; font-weight: bold;")
            return

        self.set_input_panel_enabled(False)
        self.update_session_buttons(True)
        self.processor = Processor(sample_rate=100)

        # Reset benchmark data for this run
        self.gui_benchmark_rows = []
        self.telemetry_benchmark_rows = []
        self._last_gui_perf_ns = None
        self._benchmark_saved = False

        dof_idx = self.get_dof_index()
        self.processor.active_dof = dof_idx

        try:
            self.emitter.sample_received.disconnect()
            self.emitter.session_finished.disconnect()
        except:
            pass
        self.emitter.sample_received.connect(self.handle_sample)
        self.emitter.session_finished.connect(self.handle_natural_session_complete)

        self.processor.session_type = session_type
        cycles = self.num_cycles.value()
        
        # Initialize default limit structures if the wizard hasn't been run yet
        if not hasattr(self, 'custom_limits'):
            self.custom_limits = {0: (-15.0, 15.0), 1: (-15.0, 15.0), 2: (-15.0, 15.0)}
            
        limits = {
            0: (self.min_angle_spb_0.value(), self.max_angle_spb_0.value()),
            1: (self.min_angle_spb_1.value(), self.max_angle_spb_1.value()),
            2: (self.min_angle_spb_2.value(), self.max_angle_spb_2.value())
        }
        # Keeping internal state sync'd up
        self.custom_limits = limits 
        
        if dof_idx == 3:
            # Send arrays to UI so each graph draws its TRUE individual target limits
            self.processor.target_amplitude = [(limits[i][1] - limits[i][0]) / 2.0 for i in range(3)]
            self.processor.target_offset = [(limits[i][1] + limits[i][0]) / 2.0 for i in range(3)]
            min_angle, max_angle = limits[0] # Fallback for single thread arg
        else:
            min_angle, max_angle = limits[dof_idx]
            self.processor.target_amplitude = (max_angle - min_angle) / 2.0
            self.processor.target_offset = (max_angle + min_angle) / 2.0
        
        # Pass the newly created limits dictionary down to hardware
        self.comm.start(dof_idx, session_type, cycles, min_angle, max_angle, all_limits=limits)
        
        # Set both window and hardware tracker states to active
        self.running = True 
        self.timer.start(120)

    def start_rom_assessment(self):
        """
        Initiate the ROM Wizard. 
        """
        if self.comm.running: 
            self.report_log.append("⚠️ Cannot run ROM assessment while a session is active!")
            return
            
        dof_idx = self.get_dof_index()
        
        # Maps user selection to individual hardware channels
        hw_mapping = {0: [0], 1: [1], 2: [2], 3: [0, 1, 2]}
        self.rom_tracked_indices = hw_mapping.get(dof_idx, [])
        
        if not self.rom_tracked_indices:
            self.report_log.append("❌ Invalid DOF selection. Aborting.")
            return

        self.report_log.append("\n=== Range of Motion Wizard: Step 1 of 3 ===")
        self.report_log.append("ACTION: Manually hold the patient's ankle at physical neutral (perpendicular).")
        self.report_log.append("Once aligned, click [Confirm Neutral (Set Zero)] below to lock the reference.")

        # Map active physical axes based on ODrive configurations
        odrive_lookup = {0: (self.comm.odrv1, 1), 1: (self.comm.odrv0, 1), 2: (self.comm.odrv0, 0)}
        self.rom_active_axes = []
        
        for idx in self.rom_tracked_indices:
            drive, axis_idx = odrive_lookup.get(idx, (None, None))
            if drive is not None:
                axis = drive.axis0 if axis_idx == 0 else drive.axis1
                try:
                    axis.requested_state = 1  # AXIS_STATE_IDLE (Disable torque for back-driving)
                except Exception as e:
                    self.report_log.append(f"⚠️ Warning resetting Axis {idx} state: {e}")
                self.rom_active_axes.append((axis, idx))
            else:
                self.report_log.append(f"❌ Hardware connection for Axis {idx} missing!")

        if not self.rom_active_axes:
            return

        # Advance wizard button to Step 2 state
        self.rom_wizard_btn.setText("Confirm Neutral (Set Zero)")
        self.rom_wizard_btn.setStyleSheet("background-color: #d97706; color: white; font-weight: bold;")  # Amber/Orange
        self.rom_wizard_btn.clicked.disconnect()
        self.rom_wizard_btn.clicked.connect(self.tare_rom_assessment)

    def tare_rom_assessment(self):
        """
        Zero-reference capture.
        """
        self.report_log.append("\n=== Range of Motion Wizard: Step 2 of 3 ===")
        self.report_log.append("ACTION: Neutral baseline zeroed!")
        self.report_log.append("Now, slowly move the ankle to its safe maximum and minimum limits.")
        self.report_log.append("Click [Lock & Save Safe Limits] when done.")

        self.rom_offsets = {}
        self.captured_mins = {}
        self.captured_maxs = {}

        for axis, idx in self.rom_active_axes:
            try:
                # Record current physical encoder state as the zero reference offset
                self.rom_offsets[idx] = axis.encoder.pos_estimate
            except Exception as e:
                self.rom_offsets[idx] = 0.0
                self.report_log.append(f"❌ Error reading encoder on Axis {idx}: {e}")

            # Initialize custom boundaries relative to new zero reference
            self.captured_mins[idx] = 0.0
            self.captured_maxs[idx] = 0.0

        # Temporarily disconnect standard real-time graph updates to track bounds
        try:
            self.timer.timeout.disconnect()
        except TypeError:
            pass

        self.timer.timeout.connect(self.track_live_human_rom)
        self.timer.start(100)  # Check boundary positions at 10Hz

        # Advance wizard button to Step 3 state
        self.rom_wizard_btn.setText("Lock & Save Safe Limits")
        self.rom_wizard_btn.setStyleSheet("background-color: #238636; color: white; font-weight: bold;")  # Green
        self.rom_wizard_btn.clicked.disconnect()
        self.rom_wizard_btn.clicked.connect(self.save_rom_assessment)

    def track_live_human_rom(self):
        """
        Active Boundary Monitor.
        
        """
        try:
            for axis, idx in self.rom_active_axes:
                gr = MOTOR_PARAMS[idx]['gr']
                curr_turns = axis.encoder.pos_estimate
                
                # Calculate physical deflection relative to our custom zero baseline
                offset_turns = self.rom_offsets.get(idx, 0.0)
                relative_turns = curr_turns - offset_turns
                curr_deg = (relative_turns / gr) * 360.0
                
                # Expand operational boundaries dynamically
                if curr_deg < self.captured_mins[idx]: 
                    self.captured_mins[idx] = curr_deg
                if curr_deg > self.captured_maxs[idx]: 
                    self.captured_maxs[idx] = curr_deg

                # Dynamically write updated boundaries into the GUI spinbox fields
                if idx == 0:
                    self.min_angle_spb_0.setValue(int(self.captured_mins[0]))
                    self.max_angle_spb_0.setValue(int(self.captured_maxs[0]))
                elif idx == 1:
                    self.min_angle_spb_1.setValue(int(self.captured_mins[1]))
                    self.max_angle_spb_1.setValue(int(self.captured_maxs[1]))
                elif idx == 2:
                    self.min_angle_spb_2.setValue(int(self.captured_mins[2]))
                    self.max_angle_spb_2.setValue(int(self.captured_maxs[2]))

        except Exception:
            pass  # Absorb communication dropouts safely during manual manipulation

    def save_rom_assessment(self):
        """
        Complete ROM Wizard.
        
        """
        self.timer.stop()
        try:
            self.timer.timeout.disconnect()
        except TypeError:
            pass
        
        SAFETY_PADDING = 2.0  # Safe offset buffer in degrees to prevent joint strain/impacts
        
        if not hasattr(self, 'custom_limits'):
            self.custom_limits = {}
            
        self.report_log.append("\n=== Range of Motion Wizard: Step 3 of 3 ===")
        self.report_log.append("Saving boundaries with safe buffers applied:")

        for idx in self.rom_tracked_indices:
            raw_min = self.captured_mins.get(idx, 0.0)
            raw_max = self.captured_maxs.get(idx, 0.0)

            # Apply safety buffers (move limits inward to protect the joint)
            final_min = raw_min + SAFETY_PADDING
            final_max = raw_max - SAFETY_PADDING
            
            # Enforce numerical boundaries (limits shouldn't cross their nominal zero point)
            if final_min > 0: final_min = 0.0
            if final_max < 0: final_max = 0.0

            self.custom_limits[idx] = (final_min, final_max)
            self.report_log.append(f" • Axis {idx} -> Safe Min: {final_min:.1f}° | Safe Max: {final_max:.1f}°")
        
        # Commit finalized boundaries to corresponding on-screen controls
        if 0 in self.custom_limits:
            self.min_angle_spb_0.setValue(int(self.custom_limits[0][0]))
            self.max_angle_spb_0.setValue(int(self.custom_limits[0][1]))
        if 1 in self.custom_limits:
            self.min_angle_spb_1.setValue(int(self.custom_limits[1][0]))
            self.max_angle_spb_1.setValue(int(self.custom_limits[1][1]))
        if 2 in self.custom_limits:
            self.min_angle_spb_2.setValue(int(self.custom_limits[2][0]))
            self.max_angle_spb_2.setValue(int(self.custom_limits[2][1]))

        self.report_log.append("Safe limits configured. System ready for session.")

        # Re-enable the standard real-time scrolling plot telemetry loops
        self.timer.timeout.connect(self.update_ui)
        self.timer.start(120)
        
        # Revert button back to start state
        self.rom_wizard_btn.setText(" Measure Patient ROM")
        self.rom_wizard_btn.setStyleSheet("background-color: #5c6bc0; color: white; font-weight: bold;")
        self.rom_wizard_btn.clicked.disconnect()
        self.rom_wizard_btn.clicked.connect(self.start_rom_assessment)

    def save_performance_benchmark(self):
        """
        Saves raw benchmark measurements for publication-quality
        reproducibility of the real-time performance results.
        """

        if self._benchmark_saved:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        output_dir = os.path.join(
            os.getcwd(),
            "benchmark_logs"
        )

        os.makedirs(output_dir, exist_ok=True)

        # --------------------------------------------
        # Actual hardware/control-loop periods
        # --------------------------------------------
        loop_path = os.path.join(
            output_dir,
            f"control_loop_timing_{timestamp}.csv"
        )

        pd.DataFrame(
            self.comm.loop_benchmark_rows
        ).to_csv(loop_path, index=False)

        # --------------------------------------------
        # Actual GUI callback periods
        # --------------------------------------------
        gui_path = os.path.join(
            output_dir,
            f"gui_refresh_timing_{timestamp}.csv"
        )

        pd.DataFrame(
            self.gui_benchmark_rows
        ).to_csv(gui_path, index=False)

        # --------------------------------------------
        # Control-thread-to-GUI latency
        # --------------------------------------------
        latency_path = os.path.join(
            output_dir,
            f"telemetry_latency_{timestamp}.csv"
        )

        pd.DataFrame(
            self.telemetry_benchmark_rows
        ).to_csv(latency_path, index=False)

        # --------------------------------------------
        # Full target-versus-measured trajectory
        # --------------------------------------------
        trajectory_path = os.path.join(
            output_dir,
            f"trajectory_benchmark_{timestamp}.csv"
        )

        self.processor.export_csv(trajectory_path)

        self._benchmark_saved = True

        print("\n=== PERFORMANCE BENCHMARK SAVED ===")
        print(f"Control-loop timing: {loop_path}")
        print(f"GUI timing:          {gui_path}")
        print(f"Telemetry latency:   {latency_path}")
        print(f"Trajectory data:     {trajectory_path}")
        print("===================================\n")

    def stop_session(self):
      
        if not self.comm.running: return 
        
        self.comm.stop()
        self.timer.stop()
        # Save whatever benchmark data were collected before manual stop
        self.save_performance_benchmark()
        self.conn_label.setText("Robot: Disconnected")
        self.running = False

        # Unlock input panel
        self.set_input_panel_enabled(True)

        # Enable Start, disable Stop
        self.update_session_buttons(False)

        summary = self.processor.get_summary()
        patient_id = self.patient_id.text()

        if self.rb_df_pf.isChecked():
            current_dof_text = "Dorsiflexion / Plantarflexion"
        elif self.rb_inv_ev.isChecked():
            current_dof_text = "Inversion / Eversion"
        elif self.rb_abd_add.isChecked():
            current_dof_text = "Abduction / Adduction"
        elif self.rb_combine.isChecked():
            current_dof_text = "Combine (All DOFs)"
        else:
            current_dof_text = "Unknown"

        prev = self.history_manager.get_last_session(patient_id, dof_text=current_dof_text)
        self.text_session_report.append(
            f"Stopped session for DOF: {current_dof_text}\n"
            f"Summary: ROM={summary['ROM']:.2f}°, PeakT={summary['peak_torque']:.2f} Nm, "
            f"PeakVel={summary['peak_vel']:.2f} deg/s, PeakIq={summary['peak_iq']:.2f} A"
        )

        if prev:
            self.text_session_report.append(f"\n=== PROGRESS COMPARISON === ({current_dof_text}) ===")
            def calculate_diff(curr, old, name, better_is_higher=True):
                old_val = float(old)
                if old_val == 0: return f"{name}: First session baseline."
                diff = ((curr - old_val) / old_val) * 100
                status = "IMPROVED" if (diff > 0) == better_is_higher else "DECLINED"
                return f"{name}: {diff:+.1f}% ({status})"

            self.text_session_report.append(calculate_diff(summary['ROM'], prev['ROM'], "Range of Motion"))
            self.text_session_report.append(calculate_diff(summary['peak_torque'], prev['PeakTorque'], "Peak Torque"))
            self.text_session_report.append(calculate_diff(summary['rmse'], prev['RMSE'], "Accuracy (RMSE)", better_is_higher=False))
            self.text_session_report.append("===========================\n")
        else:
            self.text_session_report.append(f"\nNo previous data found for {current_dof_text}. Baseline established.")

        self.history_manager.save_session_summary(patient_id, summary, dof_text=current_dof_text)

    def compile_session_summary(self):
        try:
            patient_id = self.patient_id.text().strip()
            if not patient_id:
                self.text_session_report.setText("Error: Enter Patient ID to generate report.")
                return

            if not self.processor.reps:
                self.text_session_report.setText("No repetitions detected during this session.")
                return

            current_dof_idx = self.get_dof_index()
            dof_map = {0: "Dorsiflexion / Plantarflexion", 1: "Inversion / Eversion", 2: "Abduction / Adduction", 3: "Combine (All DOFs)"}
            current_dof_text = dof_map.get(current_dof_idx, "Unknown Axis")

            # FETCH THE ORIGINAL SUMMARY SO THE CSV SAVER AND PDF GENERATOR DO NOT CRASH
            summary = self.processor.get_summary()

            durations = [r.duration for r in self.processor.reps]
            avg_duration = float(np.mean(durations)) if durations else 0.0

            self.text_session_report.clear()
            self.text_session_report.append("=== CLINICAL REHABILITATION REPORT ===")
            self.text_session_report.append(f"Patient ID: {patient_id}")
            self.text_session_report.append(f"Date/Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            self.text_session_report.append(f"Mode Evaluated: {current_dof_text}")
            self.text_session_report.append(f"Session Protocol: {self.processor.session_type}")
            self.text_session_report.append("---------------------------------------")
            self.text_session_report.append(f"Total Completed Reps: {summary['reps']}")
            
            # --- CONDITIONAL TEXT GENERATION FOR TRUE COMBINE MODE Breakdown ---
            if current_dof_idx == 3:
                axis_names = ["Axis 0 (DF/PF)", "Axis 1 (INV/EV)", "Axis 2 (ABD/ADD)"]
                self.text_session_report.append("\n[Multi-Axis Metric Breakdown]")
                for i in range(3):
                    a_roms = [r.rom_all[i] for r in self.processor.reps if r.rom_all]
                    a_torques = [r.peak_torque_all[i] for r in self.processor.reps if r.peak_torque_all]
                    a_rmses = [r.rmse_all[i] for r in self.processor.reps if r.rmse_all]
                    
                    self.text_session_report.append(f" • {axis_names[i]}:")
                    self.text_session_report.append(f"   - Avg ROM: {np.mean(a_roms):.1f}° | Max ROM: {np.max(a_roms):.1f}°")
                    self.text_session_report.append(f"   - Peak Torque: {np.max(a_torques):.2f} Nm")
                    self.text_session_report.append(f"   - Tracking Accuracy (RMSE): {np.mean(a_rmses):.2f}°")
                self.text_session_report.append("")
            else:
                self.text_session_report.append(f"Overall Range of Motion: {summary['ROM']:.1f}°")
                self.text_session_report.append(f"Peak Operational Torque: {summary['peak_torque']:.2f} Nm")
                self.text_session_report.append(f"Tracking Accuracy (RMSE): {summary['rmse']:.2f}°")
            
            self.text_session_report.append(f"Average Repetition Duration: {avg_duration:.2f} s")
            self.text_session_report.append(f"Muscle Fatigue Evident: {'YES' if summary['fatigue'] else 'NO'}")
            self.text_session_report.append("---------------------------------------")

            # --- HISTORICAL SNAPSHOT COMPARISONS ---

            prev = self.history_manager.get_last_session(patient_id, dof_text=current_dof_text)
            
            if prev:
                self.text_session_report.append("\n=== PROGRESSION COMPARED TO LAST SESSION ===")
                def calculate_diff(curr, old, label, better_is_higher=True):
                    try:
                        old_val = float(old)
                    except (ValueError, TypeError):
                        return f" • {label}: {curr:.1f} (Baseline established)"

                    if old_val == 0: 
                        return f" • {label}: {curr:.1f} (Baseline established)"
                        
                    diff = ((curr - old_val) / old_val) * 100.0
                    sign = "+" if diff >= 0 else ""
                    status = "Improvement" if (diff >= 0 if better_is_higher else diff <= 0) else "⚠️ Regression"
                    if abs(diff) < 1e-2: return f" • {label}: Unchanged (0.0%)"
                    return f" • {label}: {curr:.1f} vs Previous {old_val:.1f} -> {sign}{diff:.1f}% ({status})"

                # FIX: Match the actual exact keys found in your CSV file ('ROM', 'PeakTorque', 'RMSE')
                self.text_session_report.append(calculate_diff(summary['ROM'], prev.get('ROM'), "Range of Motion"))
                self.text_session_report.append(calculate_diff(summary['peak_torque'], prev.get('PeakTorque'), "Peak Torque"))
                self.text_session_report.append(calculate_diff(summary['rmse'], prev.get('RMSE'), "Accuracy (RMSE)", better_is_higher=False))
                self.text_session_report.append("===========================\n")
            else:
                self.text_session_report.append(f"\nNo previous data found for {current_dof_text}. Baseline established.")

            self.history_manager.save_session_summary(patient_id, summary, dof_text=current_dof_text)
            
        except Exception as e:
            # Print explicit tracebacks to terminal so we catch anything else immediately
            import traceback
            traceback.print_exc()
            print(f"Error compiling session end summary report: {e}")

    def handle_natural_session_complete(self):
        """Executed cleanly on the main GUI thread when the background hardware 
        reaches its targeted cycle count, safely resetting the control panels.
        """
        # Stop live telemetry plot updates
        self.timer.stop()
        self.conn_label.setText("Robot: Session Completed Successfully")
        self.conn_label.setStyleSheet("color: #238636; font-weight: bold;")
        self.running = False

        self.set_input_panel_enabled(True)
        self.update_session_buttons(False)

        # Save raw performance logs before generating summary
        self.save_performance_benchmark()

        self.compile_session_summary()

    def export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "", "CSV files (*.csv)")
        if path: self.processor.export_csv(path)

    def export_pdf(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF", "", "PDF files (*.pdf)")
        if path: self.processor.generate_pdf(path, {"name": self.patient_name.text(), "id": self.patient_id.text()})

def main():

    # --- CATCHES ERRORS IN THREADS ---
    def excepthook(type, value, traceback):
        # Sends error to the GUI Event Log
        print(f"CRITICAL ERROR: {value}")
        sys.__excepthook__(type, value, traceback)

    sys.excepthook = excepthook
    
    app = QApplication(sys.argv)
    win = HCIWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()

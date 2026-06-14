"""
Realistic Dataset Generator (Upgraded)

Generates synthetic mental state data simulating real-world wearable hardware:
- Circadian rhythms: Time-of-day variations in BPM and HRV
- Temporal autocorrelation: Consecutive samples are correlated
- Session-based generation: Data is generated in continuous "sessions"
- Physiological coupling: Realistic cross-feature correlations
- Motion artifacts: Bursts of noise that corrupt PPG during movement
- Transition states: Gradual shifts between mental states
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

np.random.seed(42)

# ============================================================
# CONFIGURATION
# ============================================================
N_SUBJECTS = 50
SESSIONS_PER_SUBJECT = 5
SAMPLES_PER_SESSION = 60  # e.g., 60 samples representing a 5-min session (1 sample / 5 sec)
TOTAL_SAMPLES = N_SUBJECTS * SESSIONS_PER_SUBJECT * SAMPLES_PER_SESSION

STATES = ['RELAXED', 'STRESSED', 'PROCRASTINATED']

# Base feature bounds by state
STATE_BASELINES = {
    'RELAXED': {
        'BPM': (60, 75),
        'HRV_SDNN': (50, 80),
        'HRV_RMSSD': (40, 60),
        'pNN50': (15, 25),
        'LF_HF': (1.0, 2.0),
        'Arousal': (0.2, 0.4),
        'Movement': (0.0, 0.3),
    },
    'STRESSED': {
        'BPM': (95, 130),
        'HRV_SDNN': (15, 30),
        'HRV_RMSSD': (10, 25),
        'pNN50': (2, 8),
        'LF_HF': (2.5, 5.0),
        'Arousal': (0.7, 1.0),
        'Movement': (0.4, 1.0),
    },
    'PROCRASTINATED': {
        'BPM': (70, 90),
        'HRV_SDNN': (30, 50),
        'HRV_RMSSD': (25, 40),
        'pNN50': (8, 15),
        'LF_HF': (1.5, 2.5),
        'Arousal': (0.3, 0.6),
        'Movement': (0.1, 0.5),
    }
}

# ============================================================
# SUBJECT VARIABILITY & CIRCADIAN RHYTHMS
# ============================================================

def generate_subject_baseline() -> Dict:
    """Generate unique physiological baseline for a simulated subject."""
    return {
        'bpm_offset': np.random.uniform(-10, 10),
        'hrv_multiplier': np.random.uniform(0.7, 1.3),
        'movement_baseline': np.random.uniform(0, 0.2),
        'arousal_offset': np.random.uniform(-0.1, 0.1),
        'circadian_phase': np.random.uniform(0, 2 * np.pi) # Phase shift for circadian rhythm
    }

def circadian_factor(time_of_day_hours: float, phase: float) -> float:
    """Simulate diurnal variations (e.g. higher HR in afternoon, lower at night)"""
    # 24-hour cycle
    return np.sin((time_of_day_hours / 24.0) * 2 * np.pi + phase)

# ============================================================
# SESSION GENERATION
# ============================================================

def generate_session(subject_id: int, subject: Dict, session_id: int) -> pd.DataFrame:
    """Generate a continuous sequence of samples for one session."""
    samples = []
    
    # Session metadata
    start_time = datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 30), hours=np.random.uniform(8, 22))
    current_time = start_time
    time_of_day_hours = start_time.hour + start_time.minute / 60.0
    
    circ_factor = circadian_factor(time_of_day_hours, subject['circadian_phase'])
    
    # Choose primary and maybe a transition state
    primary_state = np.random.choice(STATES)
    will_transition = np.random.rand() < 0.3
    secondary_state = np.random.choice([s for s in STATES if s != primary_state]) if will_transition else primary_state
    transition_point = np.random.randint(SAMPLES_PER_SESSION // 4, 3 * SAMPLES_PER_SESSION // 4)
    
    # Initialize autoregressive variables to create temporal smoothness
    prev_features = None

    for i in range(SAMPLES_PER_SESSION):
        # Determine current state mix
        if will_transition:
            if i < transition_point - 5:
                state_mix = {primary_state: 1.0}
            elif i > transition_point + 5:
                state_mix = {secondary_state: 1.0}
            else:
                # Linear interpolation during transition
                alpha = (i - (transition_point - 5)) / 10.0
                state_mix = {primary_state: 1.0 - alpha, secondary_state: alpha}
        else:
            state_mix = {primary_state: 1.0}
            
        current_dominant_state = max(state_mix, key=state_mix.get)
            
        # Generate raw feature base
        f_base = {}
        for feature in ['BPM', 'HRV_SDNN', 'HRV_RMSSD', 'pNN50', 'LF_HF', 'Arousal', 'Movement']:
            val = 0
            for st, weight in state_mix.items():
                vmin, vmax = STATE_BASELINES[st][feature]
                val += weight * np.random.uniform(vmin, vmax)
            f_base[feature] = val

        # Apply Subject Baseline & Circadian
        f_base['BPM'] = f_base['BPM'] + subject['bpm_offset'] + (circ_factor * 5)
        f_base['HRV_SDNN'] = f_base['HRV_SDNN'] * subject['hrv_multiplier']
        f_base['HRV_RMSSD'] = f_base['HRV_RMSSD'] * subject['hrv_multiplier']
        f_base['Movement'] += subject['movement_baseline']
        f_base['Arousal'] += subject['arousal_offset']
        
        # Temporal Autocorrelation (smoothness)
        if prev_features is not None:
            alpha_temporal = 0.7 # 70% reliance on previous state
            for k in f_base.keys():
                f_base[k] = alpha_temporal * prev_features[k] + (1 - alpha_temporal) * f_base[k]
        prev_features = f_base.copy()
        
        # Add high-frequency noise & Motion Artifacts
        noise_level = np.random.uniform(0.1, 0.3)
        motion_artifact = 0
        if np.random.rand() < 0.05 or f_base['Movement'] > 0.8:
            # Motion burst
            motion_artifact = np.random.uniform(0.5, 2.0)
            
        bpm = f_base['BPM'] + np.random.normal(0, noise_level * 2) + (motion_artifact * 15)
        sdnn = f_base['HRV_SDNN'] + np.random.normal(0, noise_level * 5)
        rmssd = f_base['HRV_RMSSD'] + np.random.normal(0, noise_level * 4)
        pnn50 = f_base['pNN50'] + np.random.normal(0, noise_level * 2)
        lf_hf = f_base['LF_HF'] + np.random.normal(0, noise_level * 0.2)
        arousal = np.clip(f_base['Arousal'] + np.random.normal(0, noise_level * 0.05), 0, 1)
        
        # Movement derived
        acc_mag = 1.0 + f_base['Movement'] * np.random.uniform(0, 0.5) + motion_artifact
        gyro_mag = f_base['Movement'] * np.random.uniform(20, 60) + (motion_artifact * 50)
        jerk = f_base['Movement'] * np.random.uniform(1, 5) + (motion_artifact * 5)
        acc_std = f_base['Movement'] * np.random.uniform(0.05, 0.3) + (motion_artifact * 0.2)
        
        # Physiological Coupling (HRV drops when BPM is high)
        if bpm > 100:
            sdnn *= 0.8
            rmssd *= 0.8
            
        # PPG and Spectral derived
        heart_raw = np.random.normal(1800, 300)
        ppg_sqi = np.clip(0.9 - (f_base['Movement'] / 2) - (motion_artifact * 0.4) + np.random.normal(0, 0.05), 0, 1.0)
        
        spectral_entropy = np.clip(0.5 + (arousal * 0.3) + np.random.normal(0, 0.1), 0, 1)
        dom_freq = np.clip(0.8 + (f_base['Movement'] * 0.5) + np.random.normal(0, 0.1), 0.1, 3)
        
        idle_sec = 0 if f_base['Movement'] > 0.3 else np.random.exponential(20)
        hr_accel_corr = np.clip((f_base['Movement'] * 0.6) + np.random.normal(0, 0.1), 0, 1)

        sample = {
            'Session_ID': f"{subject_id}_{session_id}",
            'Subject_ID': subject_id,
            'Timestamp': current_time.isoformat(),
            'BPM': np.clip(bpm, 40, 200),
            'Heart Raw': np.clip(heart_raw, 500, 3500),
            'Acc Mag (g)': np.clip(acc_mag, 0.8, 3.0),
            'Idle Sec': idle_sec,
            'SDNN (ms)': np.clip(sdnn, 5, 150),
            'RMSSD (ms)': np.clip(rmssd, 5, 100),
            'pNN50 (%)': np.clip(pnn50, 0, 50),
            'LF/HF Ratio': np.clip(lf_hf, 0.5, 10),
            'Gyro Mag (deg/s)': np.clip(gyro_mag, 0, 150),
            'Jerk (g/s)': np.clip(jerk, 0, 20),
            'Spectral Entropy': spectral_entropy,
            'Dom Freq (Hz)': dom_freq,
            'AccMag Std': np.clip(acc_std, 0, 2),
            'HR-Accel Corr': hr_accel_corr,
            'Arousal Index': arousal,
            'PPG SQI': ppg_sqi,
            'State': current_dominant_state,
            'Is_Transition': will_transition and abs(i - transition_point) <= 5
        }
        samples.append(sample)
        current_time += timedelta(seconds=5)
        
    return pd.DataFrame(samples)

def generate_dataset() -> pd.DataFrame:
    print("=" * 70)
    print("ADVANCED SYNTHETIC DATASET GENERATOR")
    print("=" * 70)
    
    all_sessions = []
    
    subject_baselines = {i: generate_subject_baseline() for i in range(N_SUBJECTS)}
    
    print(f"Generating {TOTAL_SAMPLES} samples across {N_SUBJECTS} subjects...")
    
    for subj_id in range(N_SUBJECTS):
        for sess_id in range(SESSIONS_PER_SUBJECT):
            df_sess = generate_session(subj_id, subject_baselines[subj_id], sess_id)
            all_sessions.append(df_sess)
            
    df_final = pd.concat(all_sessions, ignore_index=True)
    
    # Introduce random missing values (Sensor Dropouts) - 2%
    print("Injecting realistic sensor dropouts (2%)...")
    dropout_idx = np.random.choice(df_final.index, int(len(df_final) * 0.02), replace=False)
    for idx in dropout_idx:
        col = np.random.choice(['Heart Raw', 'BPM', 'PPG SQI'])
        df_final.loc[idx, col] = np.nan
        
    # Impute NaNs with forward fill then backward fill within subjects
    df_final = df_final.groupby('Subject_ID', group_keys=False).apply(lambda x: x.ffill().bfill())
        
    print(f"Final Dataset Shape: {df_final.shape}")
    print("Class Distribution:")
    print(df_final['State'].value_counts(normalize=True))
    
    return df_final

if __name__ == "__main__":
    df = generate_dataset()
    output_path = r"C:\Users\lenovo\Desktop\NeuroPulse\Wearable_ML_Dataset.xlsx"
    
    export_cols = [
        'Subject_ID', 'Session_ID', 'Timestamp', 'BPM', 'Heart Raw', 'Acc Mag (g)', 'Idle Sec',
        'SDNN (ms)', 'RMSSD (ms)', 'pNN50 (%)', 'LF/HF Ratio',
        'Gyro Mag (deg/s)', 'Jerk (g/s)', 'Spectral Entropy',
        'Dom Freq (Hz)', 'AccMag Std', 'HR-Accel Corr',
        'Arousal Index', 'PPG SQI', 'State', 'Is_Transition'
    ]
    
    df[export_cols].to_excel(output_path, index=False)
    print(f"Dataset successfully saved to {output_path}")

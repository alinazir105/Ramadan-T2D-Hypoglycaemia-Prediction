"""Helpers for the Shanghai T2DM CGM files."""
import glob
import os

import numpy as np
import pandas as pd


def get_files(folder):
    """List the patient files (.xls and .xlsx), skipping the summary sheet and temp files."""
    files = glob.glob(os.path.join(folder, "*.xlsx")) + glob.glob(os.path.join(folder, "*.xls"))
    return [f for f in files
            if 'Summary' not in os.path.basename(f) and not os.path.basename(f).startswith('~$')]


def load(path, verbose=False):
    """Read one patient file, tidy the column names, drop rows with no valid date."""
    d = pd.read_excel(path)
    d.columns = [c.split('(')[0].strip() for c in d.columns]      # 'CGM (mg / dl)' and 'CGM ' both become 'CGM'
    d['Date'] = pd.to_datetime(d['Date'], errors='coerce')
    n_bad = int(d['Date'].isna().sum())
    if n_bad and verbose:
        print(f"{os.path.basename(path)}: dropped {n_bad} rows with no valid date")
    d = d.dropna(subset=['Date']).sort_values('Date')
    d['CGM'] = pd.to_numeric(d['CGM'], errors='coerce')
    if 'CBG' in d:
        d['CBG'] = pd.to_numeric(d['CBG'], errors='coerce')
    return d


def event_starts(d, threshold=70, min_len=2, step_min=15):
    """Timestamp of the first reading of each event: min_len or more consecutive readings
    below the threshold, where consecutive means no more than step_min minutes apart."""
    low = (d['CGM'] < threshold).to_numpy()
    t = d['Date'].to_numpy()
    starts, run_start, n, prev_t = [], None, 0, None
    for v, ti in zip(low, t):
        contiguous = prev_t is not None and (ti - prev_t) <= np.timedelta64(step_min, 'm')
        if v and (n == 0 or contiguous):
            if n == 0:
                run_start = ti
            n += 1
        else:
            if n >= min_len:
                starts.append(run_start)
            if v:
                run_start, n = ti, 1
            else:
                n = 0
        prev_t = ti
    if n >= min_len:
        starts.append(run_start)
    return pd.to_datetime(starts)


def count_events(d, threshold=70, min_len=2, step_min=15):
    return len(event_starts(d, threshold, min_len, step_min))